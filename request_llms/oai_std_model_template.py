import json
import time
import traceback
import requests

from loguru import logger
from toolbox import get_conf, is_the_upload_folder, update_ui, update_ui_latest_msg
from shared_utils.streaming import (
    SSEParser,
    StreamedText,
    StreamingReply,
    decode_openai_event,
    decode_single_sse_chunk,
)

proxies, TIMEOUT_SECONDS, MAX_RETRY = get_conf(
    "proxies", "TIMEOUT_SECONDS", "MAX_RETRY"
)

timeout_bot_msg = (
    "[Local Message] Request timeout. Network error. Please check proxy settings in config.py."
    + "网络错误，检查代理服务器是否可用，以及代理设置的格式是否正确，格式须是[协议]://[地址]:[端口]，缺一不可。"
)


def get_full_error(chunk, stream_response):
    """
    尝试获取完整的错误信息
    """
    while True:
        try:
            chunk += next(stream_response)
        except:
            break
    return chunk


def decode_chunk(chunk):
    """
    用于解读"content"和"finish_reason"的内容（如果支持思维链也会返回"reasoning_content"内容）
    """
    decoded_chunk, event, interpreted = decode_single_sse_chunk(chunk)
    response = ""
    reasoning_content = ""
    finish_reason = "False"

    if interpreted.kind == "error":
        response = "API_ERROR"
        finish_reason = interpreted.error or "API_ERROR"
    elif interpreted.kind == "done":
        finish_reason = interpreted.finish_reason or "stop"
    elif interpreted.kind == "chunk":
        response = interpreted.content
        reasoning_content = interpreted.reasoning_content
        if interpreted.finish_reason is not None:
            finish_reason = interpreted.finish_reason

    return response, reasoning_content, finish_reason, decoded_chunk


def generate_message(input, model, key, history, max_output_token, system_prompt, temperature):
    """
    整合所有信息，选择LLM模型，生成http请求，为发送请求做准备
    """
    api_key = f"Bearer {key}"

    headers = {"Content-Type": "application/json", "Authorization": api_key}

    conversation_cnt = len(history) // 2

    messages = [{"role": "system", "content": system_prompt}]
    if conversation_cnt:
        for index in range(0, 2 * conversation_cnt, 2):
            what_i_have_asked = {}
            what_i_have_asked["role"] = "user"
            what_i_have_asked["content"] = history[index]
            what_gpt_answer = {}
            what_gpt_answer["role"] = "assistant"
            what_gpt_answer["content"] = history[index + 1]
            if what_i_have_asked["content"] != "":
                if what_gpt_answer["content"] == "":
                    continue
                if what_gpt_answer["content"] == timeout_bot_msg:
                    continue
                messages.append(what_i_have_asked)
                messages.append(what_gpt_answer)
            else:
                messages[-1]["content"] = what_gpt_answer["content"]
    what_i_ask_now = {}
    what_i_ask_now["role"] = "user"
    what_i_ask_now["content"] = input
    messages.append(what_i_ask_now)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "max_tokens": max_output_token,
    }

    return headers, payload


def get_predict_function(
        api_key_conf_name,
        max_output_token,
        disable_proxy = False,
        model_remove_prefix = [],
    ):
    """
    为openai格式的API生成响应函数，其中传入参数：
    api_key_conf_name：
        `config.py`中此模型的APIKEY的名字，例如"YIMODEL_API_KEY"
    max_output_token：
        每次请求的最大token数量，例如对于01万物的yi-34b-chat-200k，其最大请求数为4096
        ⚠️请不要与模型的最大token数量相混淆。
    disable_proxy：
        是否使用代理，True为不使用，False为使用。
    """

    APIKEY = get_conf(api_key_conf_name)

    def remove_prefix(model_name):
        # 去除模型名字的前缀，输入 volcengine-deepseek-r1-250120 会返回 deepseek-r1-250120
        if not model_remove_prefix:
            return model_name
        model_without_prefix = model_name
        for prefix in model_remove_prefix:
            if model_without_prefix.startswith(prefix):
                model_without_prefix = model_without_prefix[len(prefix):]
        return model_without_prefix

    def predict_no_ui_long_connection(
        inputs,
        llm_kwargs,
        history=[],
        sys_prompt="",
        observe_window=None,
        console_silence=False,
    ):
        """
        发送至chatGPT，等待回复，一次性完成，不显示中间过程。但内部用stream的方法避免中途网线被掐。
        inputs：
            是本次问询的输入
        sys_prompt:
            系统静默prompt
        llm_kwargs：
            chatGPT的内部调优参数
        history：
            是之前的对话列表
        observe_window = None：
            用于负责跨越线程传递已经输出的部分，大部分时候仅仅为了fancy的视觉效果，留空即可。observe_window[0]：观测窗。observe_window[1]：看门狗
        """
        from .bridge_all import model_info
        watch_dog_patience = 5  # 看门狗的耐心，设置5秒不准咬人 (咬的也不是人)
        if len(APIKEY) == 0:
            raise RuntimeError(f"APIKEY为空,请检查配置文件的{APIKEY}")
        if inputs == "":
            inputs = "你好👋"


        headers, payload = generate_message(
            input=inputs,
            model=remove_prefix(llm_kwargs["llm_model"]),
            key=APIKEY,
            history=history,
            max_output_token=max_output_token,
            system_prompt=sys_prompt,
            temperature=llm_kwargs["temperature"],
        )

        reasoning = model_info[llm_kwargs['llm_model']].get('enable_reasoning', False)

        retry = 0
        while True:
            try:
                endpoint = model_info[llm_kwargs["llm_model"]]["endpoint"]
                response = requests.post(
                    endpoint,
                    headers=headers,
                    proxies=None if disable_proxy else proxies,
                    json=payload,
                    stream=True,
                    timeout=TIMEOUT_SECONDS,
                )
                break
            except:
                retry += 1
                traceback.print_exc()
                if retry > MAX_RETRY:
                    raise TimeoutError
                if MAX_RETRY != 0:
                    logger.error(f"请求超时，正在重试 ({retry}/{MAX_RETRY}) ……")

        reply = StreamingReply()
        parser = SSEParser()
        if reasoning:
            reasoning_buffer = ""

        def absorb(events):
            nonlocal reasoning_buffer
            for event in events:
                interpreted = decode_openai_event(event)
                reply.apply(interpreted)
                if interpreted.kind == "error":
                    logger.error(interpreted.error or interpreted.raw_data)
                    raise RuntimeError(
                        f"API异常,请检测终端输出。可能的原因是:{interpreted.error}"
                    )
                if reasoning:
                    reasoning_buffer += interpreted.reasoning_content
                if interpreted.content:
                    if not console_silence:
                        print(interpreted.content, end="")
                    if observe_window is not None:
                        if len(observe_window) >= 1:
                            observe_window[0] += interpreted.content
                        if len(observe_window) >= 2:
                            if (time.time() - observe_window[1]) > watch_dog_patience:
                                raise RuntimeError("用户取消了程序。")

        resume_count = 0
        stream_response = response.iter_lines()
        while True:
            try:
                chunk = next(stream_response)
            except StopIteration:
                # EOF is not an SSE confirmation.  finish() keeps an event
                # cut in half in parser.unconfirmed_event; the text already
                # confirmed remains in reply.raw_text.
                absorb(parser.finish())
                if parser.unconfirmed_event is not None:
                    reply.mark_interrupted(
                        parser.unconfirmed_data, parser.unconfirmed_event
                    )
                elif reply.status == "streaming":
                    reply.mark_interrupted()
                break
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                OSError,
            ) as exc:
                absorb(parser.finish())
                reply.mark_interrupted(parser.unconfirmed_data, parser.unconfirmed_event)
                logger.warning(f"流式连接中断，已保留当前片段: {exc}")
                # Reconnect only when the server gave us a stable event id;
                # otherwise a replay could duplicate text.
                if reply.last_event_id is None or resume_count >= MAX_RETRY:
                    break
                resume_count += 1
                retry_headers = dict(headers)
                retry_headers.update(reply.resume_headers())
                try:
                    response = requests.post(
                        endpoint,
                        headers=retry_headers,
                        proxies=None if disable_proxy else proxies,
                        json=payload,
                        stream=True,
                        timeout=TIMEOUT_SECONDS,
                    )
                except Exception:
                    logger.exception("断流后恢复请求失败")
                    break
                parser = SSEParser()
                parser.last_event_id = reply.last_event_id
                stream_response = response.iter_lines()
                reply.status = "streaming"
                continue

            # ``iter_lines`` already removed the line terminator.  Feeding the
            # explicit newline preserves an empty line as the SSE dispatch
            # delimiter (and also makes ``data:`` without a space work).
            absorb(parser.feed_line(chunk))
            if reply.status in {"complete", "error"}:
                break

        if reply.error and reply.status == "error":
            raise RuntimeError(f"API异常,请检测终端输出。可能的原因是:{reply.error}")
        if reply.finish_reason == "length":
            raise ConnectionAbortedError(
                "正常结束，但显示Token不足，导致输出不完整，请削减单次输入的文本量。"
            )
        if reply.finish_reason == "content_filter":
            raise RuntimeError("由于提问含不合规内容被过滤。")
        if reply.raw_text == "":
            raise RuntimeError(f"获得空的回复，可能原因:{reply.finish_reason}")
        if not console_silence and reply.status != "complete":
            logger.warning(f"流式回复未确认结束，保留已收到的片段 (status={reply.status})")
        if reasoning:
            paragraphs = ''.join([f'<p style="margin: 1.25em 0;">{line}</p>' for line in reasoning_buffer.split('\n')])
            return StreamedText(
                f'''<div class="reasoning_process" >{paragraphs}</div>\n\n''' + (
                    reply.raw_text if reply.status == "complete" else reply.provisional_text()
                ),
                reply.snapshot(),
            )
        return StreamedText(
            reply.raw_text if reply.status == "complete" else reply.provisional_text(),
            reply.snapshot(),
        )

    def predict(
        inputs,
        llm_kwargs,
        plugin_kwargs,
        chatbot,
        history=[],
        system_prompt="",
        stream=True,
        additional_fn=None,
    ):
        """
        发送至chatGPT，流式获取输出。
        用于基础的对话功能。
        inputs 是本次问询的输入
        top_p, temperature是chatGPT的内部调优参数
        history 是之前的对话列表（注意无论是inputs还是history，内容太长了都会触发token数量溢出的错误）
        chatbot 为WebUI中显示的对话列表，修改它，然后yield出去，可以直接修改对话界面内容
        additional_fn代表点击的哪个按钮，按钮见functional.py
        """
        from .bridge_all import model_info
        if len(APIKEY) == 0:
            raise RuntimeError(f"APIKEY为空,请检查配置文件的{APIKEY}")
        if inputs == "":
            inputs = "你好👋"
        if additional_fn is not None:
            from core_functional import handle_core_functionality

            inputs, history = handle_core_functionality(
                additional_fn, inputs, history, chatbot
            )
        logger.info(f"[raw_input] {inputs}")
        chatbot.append((inputs, ""))
        yield from update_ui(
            chatbot=chatbot, history=history, msg="等待响应"
        )  # 刷新界面

        # check mis-behavior
        if is_the_upload_folder(inputs):
            chatbot[-1] = (
                inputs,
                f"[Local Message] 检测到操作错误！当您上传文档之后，需点击“**函数插件区**”按钮进行处理，请勿点击“提交”按钮或者“基础功能区”按钮。",
            )
            yield from update_ui(
                chatbot=chatbot, history=history, msg="正常"
            )  # 刷新界面
            time.sleep(2)

        headers, payload = generate_message(
            input=inputs,
            model=remove_prefix(llm_kwargs["llm_model"]),
            key=APIKEY,
            history=history,
            max_output_token=max_output_token,
            system_prompt=system_prompt,
            temperature=llm_kwargs["temperature"],
        )

        reasoning = model_info[llm_kwargs['llm_model']].get('enable_reasoning', False)

        history.append(inputs)
        history.append("")
        retry = 0
        while True:
            try:
                endpoint = model_info[llm_kwargs["llm_model"]]["endpoint"]
                response = requests.post(
                    endpoint,
                    headers=headers,
                    proxies=None if disable_proxy else proxies,
                    json=payload,
                    stream=True,
                    timeout=TIMEOUT_SECONDS,
                )
                break
            except:
                retry += 1
                chatbot[-1] = (chatbot[-1][0], timeout_bot_msg)
                retry_msg = (
                    f"，正在重试 ({retry}/{MAX_RETRY}) ……" if MAX_RETRY > 0 else ""
                )
                yield from update_ui(
                    chatbot=chatbot, history=history, msg="请求超时" + retry_msg
                )  # 刷新界面
                if retry > MAX_RETRY:
                    raise TimeoutError

        reply = StreamingReply()
        parser = SSEParser()
        if reasoning:
            gpt_reasoning_buffer = ""

        def sync_ui(status_text):
            display_text = (
                reply.provisional_text()
                if reply.status == "interrupted"
                else reply.raw_text
            )
            if reasoning:
                paragraphs = ''.join([f'<p style="margin: 1.25em 0;">{line}</p>' for line in gpt_reasoning_buffer.split('\n')])
                history[-1] = f'<div class="reasoning_process">{paragraphs}</div>\n\n---\n\n' + reply.raw_text
            else:
                # history contains only the model's original answer.  The
                # closing fence is added later by format_io for the preview.
                history[-1] = reply.raw_text
            chatbot[-1] = (
                history[-2],
                (f'<div class="reasoning_process">{paragraphs}</div>\n\n---\n\n' + display_text)
                if reasoning
                else display_text,
            )
            chatbot.get_cookies()["stream_state"] = reply.snapshot()
            return status_text

        stream_response = response.iter_lines()
        wait_counter = 0
        resume_count = 0
        while True:
            try:
                chunk = next(stream_response)
            except StopIteration:
                absorb_events = parser.finish()
                if parser.unconfirmed_event is not None:
                    reply.mark_interrupted(
                        parser.unconfirmed_data, parser.unconfirmed_event
                    )
                elif reply.status == "streaming":
                    reply.mark_interrupted()
                for event in absorb_events:
                    interpreted = decode_openai_event(event)
                    reply.apply(interpreted)
                    if reasoning:
                        gpt_reasoning_buffer += interpreted.reasoning_content
                if wait_counter != 0 and reply.raw_text == "":
                    yield from update_ui_latest_msg(lastmsg="模型调用失败 ...", chatbot=chatbot, history=history, msg="failed")
                break
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                OSError,
            ) as exc:
                finished = parser.finish()
                for event in finished:
                    interpreted = decode_openai_event(event)
                    reply.apply(interpreted)
                reply.mark_interrupted(parser.unconfirmed_data, parser.unconfirmed_event)
                logger.warning(f"流式连接中断，已保留当前片段: {exc}")
                if reply.last_event_id is None or resume_count >= MAX_RETRY:
                    break
                resume_count += 1
                retry_headers = dict(headers)
                retry_headers.update(reply.resume_headers())
                try:
                    response = requests.post(
                        endpoint,
                        headers=retry_headers,
                        proxies=None if disable_proxy else proxies,
                        json=payload,
                        stream=True,
                        timeout=TIMEOUT_SECONDS,
                    )
                except Exception:
                    logger.exception("断流后恢复请求失败")
                    break
                parser = SSEParser()
                parser.last_event_id = reply.last_event_id
                stream_response = response.iter_lines()
                reply.status = "streaming"
                continue

            events = parser.feed_line(chunk)
            if not events:
                continue
            error_text = None
            for event in events:
                interpreted = decode_openai_event(event)
                reply.apply(interpreted)
                if interpreted.kind == "comment":
                    wait_counter += 1
                    continue
                if reasoning:
                    gpt_reasoning_buffer += interpreted.reasoning_content
                if interpreted.kind == "error":
                    error_text = interpreted.error or interpreted.raw_data

            if error_text is not None:
                chatbot[-1] = (
                    chatbot[-1][0],
                    f"[Local Message] {reply.finish_reason or 'API_ERROR'}, 获得以下报错信息：\n"
                    + error_text,
                )
                yield from update_ui(
                    chatbot=chatbot,
                    history=history,
                    msg="API异常:" + error_text,
                )
                logger.error(error_text)
                return

            status_text = (
                f"finish_reason: {reply.finish_reason}"
                if reply.finish_reason is not None
                else f"finish_reason: {reply.finish_reason or 'null'}"
            )
            sync_ui(status_text)
            yield from update_ui(
                chatbot=chatbot, history=history, msg=status_text
            )
            if reply.status == "complete":
                logger.info(f"[response] {reply.raw_text}")
                break

        if reply.error and reply.status == "error":
            chatbot[-1] = (
                chatbot[-1][0],
                f"[Local Message] {reply.finish_reason or 'API_ERROR'}, 获得以下报错信息：\n"
                + (reply.error or ""),
            )
            yield from update_ui(chatbot=chatbot, history=history, msg="API异常")
            return
        if reply.finish_reason == "length":
            yield from update_ui(
                chatbot=chatbot,
                history=history,
                msg="正常结束，但显示Token不足，导致输出不完整，请削减单次输入的文本量。",
            )
            return
        if reply.finish_reason == "content_filter":
            yield from update_ui(
                chatbot=chatbot, history=history, msg="由于提问含不合规内容被过滤。"
            )
            return
        if reply.status != "complete":
            yield from update_ui(
                chatbot=chatbot,
                history=history,
                msg="流式连接中断，已保留未确认片段",
            )
        else:
            yield from update_ui(chatbot=chatbot, history=history, msg="完成")
        return

    return predict_no_ui_long_connection, predict
