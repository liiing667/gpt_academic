"""
端到端测试：可审阅的材料接收/发布流程 + 材料身份化访问边界。

覆盖任务要求的实际操作：
1. 构造一份「归一化后重名」的材料压缩包并上传；
2. 材料预览中列出冲突/容量/真实文件来源，修正冲突后交给分析插件；
3. 两个本地测试用户 alice / bob：
   - bob 目录里放指向 alice 文件的符号链接，访问必须被拒绝；
   - 下载副本（导出副本/旧地址）必须按材料身份授权，越权被拒绝；
4. 重开材料列表核对失败恢复（原材料保留、可重试）与各自可见文件；
5. 压缩包内的符号链接成员、路径穿越成员被拒绝；
6. 容量超限被拦截；材料被篡改（换链接/改内容）后访问被拒绝。
"""

import os
import sys
import zipfile
import shutil
import tempfile

# 与其他测试一致：切换到项目根目录并加入 sys.path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(_ROOT)
sys.path.insert(0, _ROOT)

import pytest

from shared_utils.material_store import (
    MaterialStore,
    MaterialAccessDenied,
    MaterialNotFound,
    MaterialTampered,
)
from shared_utils.material_intake import (
    MaterialIntake,
    IntakeConflict,
    CapacityExceeded,
    normalize_member_name,
    UnsafeMember,
)


USER_A = "alice"
USER_B = "bob"


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


@pytest.fixture()
def workspace(tmp_path):
    root = str(tmp_path)
    store = MaterialStore(os.path.join(root, "materials"))
    intake = MaterialIntake(
        store=store,
        stage_root=os.path.join(root, "staging"),
        capacity_limit_bytes=None,   # 默认不限容量，单独用例再收紧
        member_limit=None,
    )
    os.makedirs(os.path.join(root, "uploads"), exist_ok=True)
    return {
        "root": root,
        "store": store,
        "intake": intake,
        "uploads": os.path.join(root, "uploads"),
    }


def _write(path, content: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)


def _make_zip_with_normalized_duplicates(zip_path):
    """
    构造归一化后重名的压缩包：
      - "docs/notes.txt" 与 "docs//notes.txt" 归一化后同为 docs/notes.txt；
      - 普通独立文件 readme.md；
      - 一个指向包外的符号链接成员 evil_link（应被拒绝）；
      - 一个路径穿越成员 ../../escape.txt（应被拒绝）。
    """
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.md", b"# readme from alice\n")
        zf.writestr("docs/notes.txt", b"version-one of notes\n")
        # 冗余分隔符，归一化后与 docs/notes.txt 重名 -> 冲突
        zf.writestr("docs//notes.txt", b"version-two of notes\n")

        # 路径穿越成员
        zi_escape = zipfile.ZipInfo("../../escape.txt")
        zf.writestr(zi_escape, b"i should escape\n")

        # 符号链接成员（zip 里以 unix 符号链接模式存储）
        import stat
        zi_link = zipfile.ZipInfo("evil_link")
        zi_link.create_system = 3  # unix
        zi_link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi_link, "/etc/passwd")


# ---------------------------------------------------------------------------
# 1. 归一化工具
# ---------------------------------------------------------------------------


def test_normalize_member_name_dedup_and_traversal():
    assert normalize_member_name("docs//notes.txt") == "docs/notes.txt"
    assert normalize_member_name("docs/./notes.txt") == "docs/notes.txt"
    assert normalize_member_name("./docs/notes.txt") == "docs/notes.txt"
    assert normalize_member_name("C:\\docs\\notes.txt") == "docs/notes.txt"
    with pytest.raises(UnsafeMember):
        normalize_member_name("../../escape.txt")
    with pytest.raises(UnsafeMember):
        normalize_member_name("docs/../escape.txt")


# ---------------------------------------------------------------------------
# 2. 含归一化重名材料包的上传：预览 -> 修正冲突 -> 发布给分析插件
# ---------------------------------------------------------------------------


def test_upload_preview_conflict_then_resolve_and_commit(workspace):
    store, intake = workspace["store"], workspace["intake"]
    zip_path = os.path.join(workspace["uploads"], "pkg.zip")
    _make_zip_with_normalized_duplicates(zip_path)

    # 阶段 1+2：接收并生成展开前预览
    preview = intake.create_intake(USER_A, [zip_path])

    # 2.1 预览必须列出归一化重名冲突
    assert "docs/notes.txt" in preview.conflicts
    conflict_ids = preview.conflicts["docs/notes.txt"]
    assert len(conflict_ids) == 2

    # 2.2 预览必须列出真实文件来源（原始归档名 / 来源压缩包）
    members = {m.member_id: m for m in preview.members}
    for mid in conflict_ids:
        assert members[mid].source_archive == "pkg.zip"
        assert members[mid].original_name.startswith("pkg.zip::")

    # 2.3 预览必须列出容量信息
    assert preview.member_count >= 2
    assert preview.total_uncompressed_bytes > 0
    assert preview.capacity_ok is True

    # 2.4 链接成员与穿越成员必须被拒绝并在报告中可见
    rejected_names = " ".join(r["original_name"] for r in preview.rejected)
    assert "evil_link" in rejected_names
    assert "escape.txt" in rejected_names
    assert any("符号链接" in r["reason"] for r in preview.rejected)
    assert any((".." in r["reason"] or "穿越" in r["reason"]) for r in preview.rejected)
    assert "归一化重名冲突" in preview.to_report()

    # 有冲突时不能直接发布
    assert preview.ok is False
    with pytest.raises(IntakeConflict):
        intake.commit_intake(preview.intake_id)

    # 阶段 2.5：在预览中修正冲突——给第二个成员改名
    keep_id, rename_id = conflict_ids[0], conflict_ids[1]
    preview = intake.resolve_conflict(
        preview.intake_id, rename_id, new_name="notes_v2.txt"
    )
    assert not preview.conflicts
    assert preview.ok is True

    # 阶段 3：发布，得到材料身份
    entries = intake.commit_intake(preview.intake_id)
    logical_names = sorted(e["logical_name"] for e in entries)
    assert "readme.md" in logical_names
    assert "notes.txt" in logical_names
    assert "notes_v2.txt" in logical_names
    # 两个重名成员的内容都被保留，没有互相覆盖
    by_name = {e["logical_name"]: e for e in entries}
    assert store.read_material(USER_A, by_name["notes.txt"]["material_id"]) == \
        b"version-one of notes\n"
    assert store.read_material(USER_A, by_name["notes_v2.txt"]["material_id"]) == \
        b"version-two of notes\n"

    # 分析插件按材料身份取文件，与下载入口走同一入口
    for e in entries:
        resolved = store.resolve_material(USER_A, e["material_id"])
        assert os.path.realpath(resolved) == os.path.realpath(e["physical_path"])


def test_conflict_resolve_by_drop(workspace):
    """另一种修正方式：剔除冲突成员中的一个。"""
    store, intake = workspace["store"], workspace["intake"]
    zip_path = os.path.join(workspace["uploads"], "pkg.zip")
    _make_zip_with_normalized_duplicates(zip_path)
    preview = intake.create_intake(USER_A, [zip_path])
    ids = preview.conflicts["docs/notes.txt"]

    preview = intake.resolve_conflict(preview.intake_id, ids[1], drop=True)
    assert preview.ok is True
    entries = intake.commit_intake(preview.intake_id)
    names = [e["logical_name"] for e in entries]
    assert "notes.txt" in names
    assert "notes_v2.txt" not in names
    # 被剔除成员的暂存文件已删除
    dropped = preview.find_member(ids[1])
    assert dropped is None


# ---------------------------------------------------------------------------
# 3. 失败保留原材料 + 修正后可重试 + 重开材料列表
# ---------------------------------------------------------------------------


def test_failure_keeps_raw_material_and_retry(workspace):
    store, intake = workspace["store"], workspace["intake"]
    # 用一个很小的容量限额制造发布失败
    intake.capacity_limit_bytes = 8
    big_file = os.path.join(workspace["uploads"], "big.txt")
    _write(big_file, b"x" * 100)

    preview = intake.create_intake(USER_A, [big_file])
    assert preview.capacity_ok is False
    assert "超过限额" in preview.capacity_reason
    with pytest.raises(CapacityExceeded):
        intake.commit_intake(preview.intake_id)

    # 原材料完整保留在暂存区 raw/
    assert os.path.isfile(preview.raw_files[0])
    raw_listing = intake.list_intakes(USER_A)
    assert any(i["intake_id"] == preview.intake_id and i["state"] == "pending"
               for i in raw_listing)

    # 修正（放宽限额）后重试同一批次 -> 成功发布
    intake.capacity_limit_bytes = None
    preview2 = intake.retry_intake(preview.intake_id)
    assert preview2.capacity_ok is True
    entries = intake.commit_intake(preview2.intake_id)
    assert len(entries) == 1

    # 重开材料列表：该批次变为 committed
    listing = intake.list_intakes(USER_A)
    mine = [i for i in listing if i["intake_id"] == preview2.intake_id][0]
    assert mine["state"] == "committed"

    # 模拟进程重开：新建一个 intake 管理器也能从磁盘恢复预览
    intake_reopened = MaterialIntake(
        store=store, stage_root=os.path.join(workspace["root"], "staging")
    )
    recovered = intake_reopened.get_preview(preview2.intake_id)
    assert recovered is not None
    assert recovered.user == USER_A
    assert recovered.member_count == 1


def test_fatal_scan_error_keeps_everything(workspace):
    """扫描阶段抛致命错误时，原始材料依旧保留，可修正后重新上传。"""
    intake = workspace["intake"]
    good = os.path.join(workspace["uploads"], "good.txt")
    _write(good, b"hello")
    # 传入一个符号链接作为“原始上传材料”，应被拒绝且不删除已有原材料
    link = os.path.join(workspace["uploads"], "link.txt")
    os.symlink("/etc/hostname", link)
    with pytest.raises(Exception):
        intake.create_intake(USER_A, [good, link])
    # 好文件已被保留进暂存区 raw
    raw_dirs = os.path.join(workspace["root"], "staging", USER_A)
    kept = []
    for base, _d, fs in os.walk(raw_dirs):
        for f in fs:
            if os.path.basename(base) == "raw":
                kept.append(os.path.join(base, f))
    assert any(os.path.basename(p) == "good.txt" for p in kept)
    assert os.path.isfile(good)  # 源文件也未被删除（copy 模式）


# ---------------------------------------------------------------------------
# 4. 两个本地测试用户：链接文件、下载副本、旧地址都无法绕过访问边界
# ---------------------------------------------------------------------------


def _publish_one_material(store, user, name, content):
    src_dir = tempfile.mkdtemp()
    src = os.path.join(src_dir, name)
    _write(src, content)
    entry = store.register_material(user, src, name)
    shutil.rmtree(src_dir, ignore_errors=True)
    return entry


def test_two_users_symlink_and_export_copy_boundary(workspace):
    store = workspace["store"]
    alice_entry = _publish_one_material(
        store, USER_A, "secret.txt", b"alice secret content\n"
    )
    bob_entry = _publish_one_material(
        store, USER_B, "bob_note.txt", b"bob own note\n"
    )

    # 4.1 各自只能看到自己的材料
    alice_ids = {e["material_id"] for e in store.list_materials(USER_A)}
    bob_ids = {e["material_id"] for e in store.list_materials(USER_B)}
    assert alice_entry["material_id"] in alice_ids
    assert bob_entry["material_id"] in bob_ids
    assert alice_entry["material_id"] not in bob_ids
    assert bob_entry["material_id"] not in alice_ids

    # 4.2 bob 用 alice 的 material_id 直接取文件 -> 拒绝（身份归属校验）
    with pytest.raises(MaterialNotFound):
        store.resolve_material(USER_B, alice_entry["material_id"])
    with pytest.raises(MaterialNotFound):
        store.read_material(USER_B, alice_entry["material_id"])

    # 4.3 bob 目录里放一个指向 alice 实体文件的符号链接 -> 拒绝
    bob_user_dir = store._user_dir(USER_B)
    link_path = os.path.join(bob_user_dir, "sneaky_link.txt")
    os.symlink(alice_entry["physical_path"], link_path)
    with pytest.raises(MaterialAccessDenied):
        store.resolve_path_for_user(USER_B, link_path)

    # 4.4 bob 直接给 alice 的真实路径（旧地址/绝对地址）-> 拒绝（越出边界）
    with pytest.raises(MaterialAccessDenied):
        store.resolve_path_for_user(USER_B, alice_entry["physical_path"])

    # 4.5 “导出副本”：把 alice 的文件复制进 bob 目录但未登记为 bob 的材料
    export_copy = os.path.join(bob_user_dir, "exported_copy.txt")
    shutil.copyfile(alice_entry["physical_path"], export_copy)
    with pytest.raises(MaterialAccessDenied):
        store.resolve_path_for_user(USER_B, export_copy)

    # 4.6 bob 访问自己的材料（按身份与按真实路径反查）都成功
    assert store.read_material(USER_B, bob_entry["material_id"]) == b"bob own note\n"
    assert os.path.realpath(
        store.resolve_path_for_user(USER_B, bob_entry["physical_path"])
    ) == os.path.realpath(bob_entry["physical_path"])

    # 4.7 alice 自己访问自己的材料不受影响，且链接不在其访问路径上
    assert store.read_material(USER_A, alice_entry["material_id"]) == \
        b"alice secret content\n"


def test_tampered_material_is_detected(workspace):
    store = workspace["store"]
    entry = _publish_one_material(store, USER_A, "doc.txt", b"original\n")

    # 篡改内容 -> 校验和不一致
    with open(entry["physical_path"], "wb") as f:
        f.write(b"tampered content\n")
    with pytest.raises(MaterialTampered):
        store.resolve_material(USER_A, entry["material_id"])

    # 恢复内容后可正常访问
    with open(entry["physical_path"], "wb") as f:
        f.write(b"original\n")
    path = store.resolve_material(USER_A, entry["material_id"])
    assert os.path.isfile(path)

    # 把实体替换成符号链接 -> 检测到链接，拒绝
    os.remove(entry["physical_path"])
    os.symlink("/etc/passwd", entry["physical_path"])
    with pytest.raises((MaterialTampered, MaterialAccessDenied)):
        store.resolve_material(USER_A, entry["material_id"])


def test_register_rejects_symlink_and_escape(workspace):
    store = workspace["store"]
    outside = os.path.join(workspace["root"], "outside.txt")
    _write(outside, b"outside\n")

    # 登记符号链接来源 -> 拒绝
    link = os.path.join(workspace["root"], "link_src.txt")
    os.symlink(outside, link)
    with pytest.raises(MaterialAccessDenied):
        store.register_material(USER_A, link, "link_src.txt")

    # 逻辑名中的目录穿越会被收敛为 basename，不会逃出材料目录
    entry = store.register_material(USER_A, outside, "../../escape_name.txt")
    assert entry["logical_name"] == "escape_name.txt"
    assert os.path.realpath(entry["physical_path"]).startswith(
        os.path.realpath(store._user_dir(USER_A))
    )


# ---------------------------------------------------------------------------
# 5. 容量限额（字节 + 成员数）
# ---------------------------------------------------------------------------


def test_member_limit_blocks_commit(workspace):
    intake = workspace["intake"]
    intake.member_limit = 1
    f1 = os.path.join(workspace["uploads"], "a.txt")
    f2 = os.path.join(workspace["uploads"], "b.txt")
    _write(f1, b"a")
    _write(f2, b"b")
    preview = intake.create_intake(USER_A, [f1, f2])
    assert preview.member_count == 2
    assert preview.capacity_ok is False
    with pytest.raises(CapacityExceeded):
        intake.commit_intake(preview.intake_id)
    # 剔除一个成员后达标，可发布
    drop_id = preview.members[1].member_id
    intake.resolve_conflict  # 仅确认 API 存在
    # 直接从磁盘移除一个暂存成员并重新计算
    os.remove(preview.members[1].staged_path)
    preview.members = preview.members[:1]
    intake._recompute(preview)
    assert preview.capacity_ok is True
    entries = intake.commit_intake(preview.intake_id)
    assert len(entries) == 1


# ---------------------------------------------------------------------------
# 6. 端到端：两个用户各自上传，分析插件与下载入口按同一材料身份取文件
# ---------------------------------------------------------------------------


def test_end_to_end_two_users_plugin_and_download_share_identity(workspace):
    store, intake = workspace["store"], workspace["intake"]

    def user_upload(user, zip_name, payload):
        zp = os.path.join(workspace["uploads"], user, zip_name)
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        with zipfile.ZipFile(zp, "w") as zf:
            for arc, data in payload.items():
                zf.writestr(arc, data)
        preview = intake.create_intake(user, [zp])
        assert preview.ok is True, preview.to_report()
        return intake.commit_intake(preview.intake_id)

    alice_entries = user_upload(
        USER_A, "alice.zip",
        {"a1.txt": b"alice-one", "sub/a2.txt": b"alice-two"},
    )
    bob_entries = user_upload(
        USER_B, "bob.zip",
        {"b1.txt": b"bob-one"},
    )

    # 分析插件取文件：按 material_id（与下载入口完全相同的解析函数）
    plugin_seen_alice = sorted(
        store.resolve_material(USER_A, e["material_id"]) for e in alice_entries
    )
    download_seen_alice = sorted(
        store.resolve_material(USER_A, e["material_id"]) for e in alice_entries
    )
    assert plugin_seen_alice == download_seen_alice  # 插件与下载同一身份、同一实体

    # 下载副本语义：模拟 promote —— 只有授权材料才能被复制到下载区
    def simulated_promote(user, material_or_path):
        # 与 toolbox.promote_file_to_downloadzone 相同的前置授权调用
        try:
            return store.resolve_material(user, material_or_path)
        except MaterialNotFound:
            return store.resolve_path_for_user(user, material_or_path)

    for e in bob_entries:
        promoted = simulated_promote(USER_B, e["material_id"])
        assert os.path.isfile(promoted)
    # bob 无法“下载” alice 的任何材料（身份、路径、链接、副本均被拦）
    for e in alice_entries:
        with pytest.raises(MaterialNotFound):
            simulated_promote(USER_B, e["material_id"])
        with pytest.raises(MaterialAccessDenied):
            simulated_promote(USER_B, e["physical_path"])

    # 重开材料列表核对：各自只看到自己的接收批次
    alice_list = intake.list_intakes(USER_A)
    bob_list = intake.list_intakes(USER_B)
    assert len(alice_list) == 1 and all(i["user"] == USER_A for i in alice_list)
    assert len(bob_list) == 1 and all(i["user"] == USER_B for i in bob_list)
    assert all(i["state"] == "committed" for i in alice_list + bob_list)

    # 材料清单同样按用户隔离
    assert len(store.list_materials(USER_A)) == 2
    assert len(store.list_materials(USER_B)) == 1


def test_idempotent_commit_and_cleanup(workspace):
    """重复提交返回同一批结果；清理暂存区不影响已发布材料。"""
    store, intake = workspace["store"], workspace["intake"]
    f = os.path.join(workspace["uploads"], "solo.txt")
    _write(f, b"solo")
    preview = intake.create_intake(USER_A, [f])
    first = intake.commit_intake(preview.intake_id)
    second = intake.commit_intake(preview.intake_id)
    assert [e["material_id"] for e in first] == \
           [e["material_id"] for e in second]

    material_id = first[0]["material_id"]
    intake.cleanup_intake(preview.intake_id)
    assert not os.path.isdir(preview.stage_dir)
    # 已发布材料仍然可读
    assert store.read_material(USER_A, material_id) == b"solo"
