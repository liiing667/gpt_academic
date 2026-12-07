"""
material_intake.py
==================

可审阅的材料接收（上传）与发布流程。

流程总览（三阶段，任意阶段失败都不会破坏原始上传材料）：

    原始上传文件
        │  1. stage_intake   —— 原子搬运到隔离暂存区（staging），原始文件保留
        ▼
    暂存区 + 预览报告
        │  2. preview_intake —— 展开前列出：归一化冲突、容量、真实文件来源
        ▼
    用户在预览中修正冲突（重命名 / 剔除）
        │  3. commit_intake  —— 校验通过后登记为材料身份并发布；
        │                       失败则原材料仍完整保留在暂存区，修正后可重试
        ▼
    MaterialStore（身份化材料，分析插件与下载入口按同一 material_id 取文件）

关键安全点：
- 解压全程拒绝路径穿越（..、绝对路径、盘符）与任何符号链接/硬链接成员；
- 路径 *归一化* 后重名的成员会被识别为冲突，绝不静默互相覆盖；
- 容量在真正落盘发布前统计（成员数、解压后字节、暂存占用）并与限额比较；
- 每个成员都记录归档内原始名与归一化名，展示真实文件来源；
- commit 失败时暂存区与原始文件均保留，支持修正后重试。
"""

from __future__ import annotations

import os
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from shared_utils.material_store import (
    MaterialStore,
    MaterialError,
    MaterialAccessDenied,
    is_within,
    sha256_of_file,
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class StagedMember:
    """暂存区中的一个待接收成员（普通文件）。"""

    member_id: str                 # 暂存区内稳定编号
    logical_path: str              # 归一化后的相对路径（posix 风格，仅作展示/冲突判定）
    normalized_name: str           # 归一化后的最终展示名（basename）
    original_name: str             # 归档内原始成员名（未归一化）
    staged_path: str               # 暂存区中的真实落盘路径
    size: int
    sha256: str
    source_archive: Optional[str]  # 来源压缩包名；独立上传文件为 None
    is_link: bool = False          # 是否为链接成员（链接成员一律拒绝接收）
    link_target: Optional[str] = None
    conflict_group: Optional[str] = None  # 冲突组键（归一化重名时填充）


@dataclass
class IntakePreview:
    """展开前的可审阅预览报告。"""

    intake_id: str
    user: str
    raw_files: List[str]
    stage_dir: str
    members: List[StagedMember] = field(default_factory=list)
    conflicts: Dict[str, List[str]] = field(default_factory=dict)  # 冲突组 -> member_id 列表
    rejected: List[dict] = field(default_factory=list)             # 被拒绝的成员（链接/穿越等）
    total_uncompressed_bytes: int = 0
    total_staged_bytes: int = 0
    member_count: int = 0
    capacity_ok: bool = True
    capacity_limit_bytes: Optional[int] = None
    capacity_reason: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        """无冲突、容量达标、无致命错误才允许直接发布。

        被安全策略拒绝的成员（链接/穿越）已被剔除，不阻止其余安全成员发布，
        但会在预览报告与 ``rejected`` 中明确列出供审阅。
        """
        return (
            self.error is None
            and not self.conflicts
            and self.capacity_ok
        )

    @property
    def has_rejections(self) -> bool:
        return bool(self.rejected)

    def to_report(self) -> str:
        """生成人类可读的审阅报告（用于界面预览/日志审计）。"""
        lines = [
            f"材料接收预览 intake={self.intake_id} user={self.user}",
            f"原始文件 {len(self.raw_files)} 个；暂存目录: {self.stage_dir}",
            f"成员数={self.member_count}；"
            f"解压后合计={self.total_uncompressed_bytes} 字节；"
            f"暂存实际占用={self.total_staged_bytes} 字节；"
            f"容量限额={self.capacity_limit_bytes} 字节；"
            f"容量检查={'通过' if self.capacity_ok else '超限: ' + str(self.capacity_reason)}",
        ]
        if self.conflicts:
            lines.append("")
            lines.append(f"⚠️ 检测到 {len(self.conflicts)} 组归一化重名冲突（展开后会互相覆盖，必须先修正）:")
            for key, ids in self.conflicts.items():
                lines.append(f"  - 冲突名 `{key}`:")
                for mid in ids:
                    m = self.find_member(mid)
                    if m:
                        lines.append(
                            f"      · {m.member_id} 来源={m.source_archive or '独立文件'} "
                            f"原始名={m.original_name} 大小={m.size}B sha256={m.sha256[:12]}…"
                        )
        if self.rejected:
            lines.append("")
            lines.append(f"⛔ {len(self.rejected)} 个成员被安全策略拒绝（不会发布）:")
            for r in self.rejected:
                lines.append(f"  - {r.get('original_name')}: {r.get('reason')}")
        lines.append("")
        lines.append("成员清单（真实文件来源）:")
        for m in self.members:
            flag = " [冲突]" if m.conflict_group else ""
            lines.append(
                f"  · {m.member_id} {m.logical_path} "
                f"<- {m.source_archive or '独立文件'}::{m.original_name} "
                f"({m.size}B){flag}"
            )
        if self.error:
            lines.append("")
            lines.append(f"❌ 接收流程错误: {self.error}")
        return "\n".join(lines)

    def find_member(self, member_id: str) -> Optional[StagedMember]:
        for m in self.members:
            if m.member_id == member_id:
                return m
        return None


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class IntakeError(MaterialError):
    """接收流程通用错误。"""


class UnsafeMember(IntakeError):
    """成员路径不安全（穿越 / 绝对路径等）。"""


class IntakeConflict(IntakeError):
    """仍存在未修正的冲突，拒绝发布。"""


class CapacityExceeded(IntakeError):
    """超出容量限额。"""


# ---------------------------------------------------------------------------
# 路径归一化
# ---------------------------------------------------------------------------


def normalize_member_name(original_name: str) -> str:
    """
    将归档成员名归一化为相对 posix 路径：
    - 统一斜杠方向、去除盘符/前导斜杠/冗余分隔符/`.` 组件；
    - 做 Unicode NFC 归一化（避免 macOS 分解式文件名造成的重名）；
    - 出现 `..` 组件直接判为路径穿越并抛出 UnsafeMember。

    两个原始名不同但归一化后相同的成员，正是「归一化重名」冲突的来源。
    """
    import unicodedata

    import re

    name = original_name.replace("\\", "/")
    # 去掉 Windows 盘符（Linux 上 os.path.splitdrive 不识别，需用正则），如 C:
    name = re.sub(r"^[A-Za-z]:", "", name).lstrip("/")
    parts = []
    for part in name.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise UnsafeMember(f"成员路径包含 '..' 穿越组件: {original_name}")
        parts.append(unicodedata.normalize("NFC", part))
    if not parts:
        raise UnsafeMember(f"成员归一化后为空路径: {original_name}")
    return "/".join(parts)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    import stat

    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


class MaterialIntake:
    """
    材料接收/发布流程管理器。

    目录布局::

        stage_root/<user>/<intake_id>/
            raw/        # 原始上传材料（失败时保留，可重试）
            work/       # 每个成员一份独立暂存文件（m0001, m0002, ...），互不覆盖
            preview.json
            committed.marker   # 发布成功后写入
    """

    def __init__(
        self,
        store: MaterialStore,
        stage_root: str,
        capacity_limit_bytes: Optional[int] = None,
        member_limit: Optional[int] = None,
    ):
        self.store = store
        self.stage_root = os.path.abspath(stage_root)
        self.capacity_limit_bytes = capacity_limit_bytes
        self.member_limit = member_limit
        os.makedirs(self.stage_root, exist_ok=True)
        self._previews: Dict[str, IntakePreview] = {}

    # -- 内部工具 -----------------------------------------------------------

    def _stage_paths(self, user: str, intake_id: str):
        base = os.path.join(self.stage_root, user, intake_id)
        return base, os.path.join(base, "raw"), os.path.join(base, "work")

    def _unique_raw_name(self, raw_dir: str, name: str) -> str:
        candidate = os.path.join(raw_dir, name)
        if not os.path.exists(candidate):
            return candidate
        stem, ext = os.path.splitext(name)
        idx = 1
        while True:
            candidate = os.path.join(raw_dir, f"{stem}.{idx}{ext}")
            if not os.path.exists(candidate):
                return candidate
            idx += 1

    def _stage_member_file(
        self, work_dir: str, member_seq: int, stream, original_name: str
    ) -> StagedMember:
        member_id = f"m{member_seq:04d}"
        staged_path = os.path.join(work_dir, member_id)
        with open(staged_path, "wb") as dst:
            shutil.copyfileobj(stream, dst)
        size = os.path.getsize(staged_path)
        return StagedMember(
            member_id=member_id,
            logical_path="",
            normalized_name="",
            original_name=original_name,
            staged_path=staged_path,
            size=size,
            sha256=sha256_of_file(staged_path),
            source_archive=None,
        )

    # -- 阶段 1+2：暂存并生成预览 ------------------------------------------

    def create_intake(
        self, user: str, raw_files: List[str], *, move_raw: bool = False
    ) -> IntakePreview:
        """
        接收一批原始上传文件，搬运到隔离暂存区并扫描，返回展开前预览。

        任何异常都不会修改/删除 raw_files 本身（move_raw=True 时仅在成功
        搬运后才继续），原始材料始终可在暂存区 raw/ 中找到，支持重试。
        """
        import stat
        import tarfile

        intake_id = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(4).hex()
        base, raw_dir, work_dir = self._stage_paths(user, intake_id)
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(work_dir, exist_ok=True)

        kept_raw: List[str] = []
        try:
            # 1. 原子搬运原始文件到 raw/
            for rf in raw_files:
                if os.path.islink(rf) or not os.path.isfile(rf):
                    raise IntakeError(f"原始上传材料无效（链接或不存在）: {rf}")
                dst = self._unique_raw_name(raw_dir, os.path.basename(rf))
                if move_raw:
                    shutil.move(rf, dst)
                else:
                    shutil.copyfile(rf, dst)
                kept_raw.append(dst)

            preview = IntakePreview(
                intake_id=intake_id,
                user=user,
                raw_files=kept_raw,
                stage_dir=base,
                capacity_limit_bytes=self.capacity_limit_bytes,
            )
            seq = 0

            # 2. 逐个扫描：独立文件直接暂存；压缩包逐成员安全展开到独立文件
            for raw_path in kept_raw:
                ext = os.path.splitext(raw_path)[1].lower()
                if ext in (".zip", ".tar", ".gz", ".bz2", ".tgz"):
                    archive_name = os.path.basename(raw_path)
                    if zipfile.is_zipfile(raw_path):
                        with zipfile.ZipFile(raw_path) as zf:
                            for info in zf.infolist():
                                seq += 1
                                self._consume_zip_member(
                                    zf, info, archive_name, work_dir, seq, preview
                                )
                        continue
                    if tarfile.is_tarfile(raw_path):
                        with tarfile.open(raw_path, "r:*") as tf:
                            for tinfo in tf.getmembers():
                                seq += 1
                                self._consume_tar_member(
                                    tf, tinfo, archive_name, work_dir, seq, preview
                                )
                        continue
                    # 非压缩 gz（单文件）等情况：按独立文件处理
                if ext == ".rar" or ext == ".7z":
                    preview.rejected.append(
                        {
                            "original_name": os.path.basename(raw_path),
                            "reason": "暂不支持的压缩格式，请转换为 zip/tar 后重试（原材料已保留）",
                        }
                    )
                    continue
                seq += 1
                with open(raw_path, "rb") as src:
                    member = self._stage_member_file(
                        work_dir, seq, src, os.path.basename(raw_path)
                    )
                member.logical_path = normalize_member_name(member.original_name)
                member.normalized_name = os.path.basename(member.logical_path)
                preview.members.append(member)

            self._recompute(preview)
            self._previews[intake_id] = preview
            self._persist_preview(preview)
            return preview
        except Exception:
            # 致命错误：保留全部原材料与已暂存内容，记录错误后抛出，供修正重试
            fail_preview = IntakePreview(
                intake_id=intake_id,
                user=user,
                raw_files=kept_raw,
                stage_dir=base,
                capacity_limit_bytes=self.capacity_limit_bytes,
            )
            fail_preview.error = "接收扫描失败，原材料已完整保留在暂存区，修正后可重试"
            self._previews[intake_id] = fail_preview
            self._persist_preview(fail_preview)
            raise

    # -- 压缩成员处理 -------------------------------------------------------

    def _consume_zip_member(self, zf, info, archive_name, work_dir, seq, preview):
        # 目录成员跳过（不产生材料）
        if info.is_dir():
            return
        # 符号链接成员：直接拒绝，不允许进入用户目录
        if _is_zip_symlink(info):
            preview.rejected.append(
                {
                    "original_name": f"{archive_name}::{info.filename}",
                    "reason": "压缩包内的符号链接成员，可能指向他人文件，已拒绝",
                }
            )
            return
        try:
            logical = normalize_member_name(info.filename)
        except UnsafeMember as e:
            preview.rejected.append(
                {"original_name": f"{archive_name}::{info.filename}", "reason": str(e)}
            )
            return
        with zf.open(info, "r") as src:
            member = self._stage_member_file(
                work_dir, seq, src, f"{archive_name}::{info.filename}"
            )
        member.logical_path = logical
        member.normalized_name = os.path.basename(logical)
        member.source_archive = archive_name
        preview.members.append(member)

    def _consume_tar_member(self, tf, tinfo, archive_name, work_dir, seq, preview):
        import tarfile

        if tinfo.isdir():
            return
        # tar 的符号链接/硬链接成员一律拒绝（硬链接可能指向包外/他人文件）
        if tinfo.issym() or tinfo.islnk():
            kind = "符号链接" if tinfo.issym() else "硬链接"
            preview.rejected.append(
                {
                    "original_name": f"{archive_name}::{tinfo.name}",
                    "reason": f"压缩包内的{kind}成员，可能指向他人文件，已拒绝",
                }
            )
            return
        if not tinfo.isfile():
            preview.rejected.append(
                {
                    "original_name": f"{archive_name}::{tinfo.name}",
                    "reason": f"不支持的成员类型，已拒绝",
                }
            )
            return
        try:
            logical = normalize_member_name(tinfo.name)
        except UnsafeMember as e:
            preview.rejected.append(
                {"original_name": f"{archive_name}::{tinfo.name}", "reason": str(e)}
            )
            return
        extracted = tf.extractfile(tinfo)
        if extracted is None:
            preview.rejected.append(
                {
                    "original_name": f"{archive_name}::{tinfo.name}",
                    "reason": "成员无法读取，已拒绝",
                }
            )
            return
        with extracted as src:
            member = self._stage_member_file(
                work_dir, seq, src, f"{archive_name}::{tinfo.name}"
            )
        member.logical_path = logical
        member.normalized_name = os.path.basename(logical)
        member.source_archive = archive_name
        preview.members.append(member)

    # -- 冲突 / 容量计算 ----------------------------------------------------

    def _recompute(self, preview: IntakePreview) -> None:
        """根据当前成员重新计算冲突组与容量统计。修正冲突后可重新调用。"""
        groups: Dict[str, List[str]] = {}
        for m in preview.members:
            groups.setdefault(m.logical_path, []).append(m.member_id)
        preview.conflicts = {k: v for k, v in groups.items() if len(v) > 1}
        for m in preview.members:
            m.conflict_group = m.logical_path if m.logical_path in preview.conflicts else None

        preview.member_count = len(preview.members)
        preview.total_uncompressed_bytes = sum(m.size for m in preview.members)
        preview.total_staged_bytes = preview.total_uncompressed_bytes
        if os.path.isdir(preview.stage_dir):
            preview.total_staged_bytes = self._dir_size(preview.stage_dir)

        preview.capacity_ok = True
        preview.capacity_reason = None
        if self.capacity_limit_bytes is not None and \
                preview.total_uncompressed_bytes > self.capacity_limit_bytes:
            preview.capacity_ok = False
            preview.capacity_reason = (
                f"解压后 {preview.total_uncompressed_bytes}B 超过限额 "
                f"{self.capacity_limit_bytes}B"
            )
        if self.member_limit is not None and preview.member_count > self.member_limit:
            preview.capacity_ok = False
            reason = f"成员数 {preview.member_count} 超过限额 {self.member_limit}"
            preview.capacity_reason = (
                reason if preview.capacity_reason is None
                else preview.capacity_reason + "; " + reason
            )

    @staticmethod
    def _dir_size(path: str) -> int:
        total = 0
        for root, _dirs, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
        return total

    # -- 预览持久化（失败恢复 / 重开列表） ----------------------------------

    def _preview_json_path(self, preview: IntakePreview) -> str:
        return os.path.join(preview.stage_dir, "preview.json")

    def _persist_preview(self, preview: IntakePreview) -> None:
        import json

        payload = {
            "intake_id": preview.intake_id,
            "user": preview.user,
            "raw_files": preview.raw_files,
            "stage_dir": preview.stage_dir,
            "members": [m.__dict__ for m in preview.members],
            "conflicts": preview.conflicts,
            "rejected": preview.rejected,
            "total_uncompressed_bytes": preview.total_uncompressed_bytes,
            "total_staged_bytes": preview.total_staged_bytes,
            "member_count": preview.member_count,
            "capacity_ok": preview.capacity_ok,
            "capacity_limit_bytes": preview.capacity_limit_bytes,
            "capacity_reason": preview.capacity_reason,
            "error": preview.error,
        }
        with open(self._preview_json_path(preview), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def list_intakes(self, user: Optional[str] = None) -> List[dict]:
        """
        重开材料列表：扫描暂存区，返回各次接收的状态（含失败/待修正/已发布），
        用于核对失败恢复。
        """
        import json

        result = []
        user_dirs = [user] if user else os.listdir(self.stage_root)
        for u in user_dirs:
            udir = os.path.join(self.stage_root, u)
            if not os.path.isdir(udir):
                continue
            for intake_id in os.listdir(udir):
                pj_path = os.path.join(udir, intake_id, "preview.json")
                marker = os.path.join(udir, intake_id, "committed.marker")
                if not os.path.isfile(pj_path):
                    continue
                with open(pj_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                payload["state"] = "committed" if os.path.isfile(marker) else "pending"
                result.append(payload)
        return result

    def get_preview(self, intake_id: str) -> Optional[IntakePreview]:
        if intake_id in self._previews:
            return self._previews[intake_id]
        # 进程重开后从磁盘恢复
        import json

        for u in os.listdir(self.stage_root):
            pj_path = os.path.join(self.stage_root, u, intake_id, "preview.json")
            if os.path.isfile(pj_path):
                with open(pj_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                preview = IntakePreview(
                    intake_id=payload["intake_id"],
                    user=payload["user"],
                    raw_files=payload["raw_files"],
                    stage_dir=payload["stage_dir"],
                    members=[StagedMember(**m) for m in payload["members"]],
                    conflicts=payload["conflicts"],
                    rejected=payload["rejected"],
                    total_uncompressed_bytes=payload["total_uncompressed_bytes"],
                    total_staged_bytes=payload["total_staged_bytes"],
                    member_count=payload["member_count"],
                    capacity_ok=payload["capacity_ok"],
                    capacity_limit_bytes=payload["capacity_limit_bytes"],
                    capacity_reason=payload["capacity_reason"],
                    error=payload["error"],
                )
                self._previews[intake_id] = preview
                return preview
        return None

    # -- 阶段 2.5：在预览中修正冲突 ----------------------------------------

    def resolve_conflict(
        self,
        intake_id: str,
        member_id: str,
        *,
        new_name: Optional[str] = None,
        drop: bool = False,
    ) -> IntakePreview:
        """
        在材料预览中修正一个冲突成员：
        - drop=True：剔除该成员（删除其暂存文件，不发布）；
        - new_name：给该成员换一个归一化后不与其他成员重名的名字（仅 basename）。
        修正后重新计算冲突/容量并持久化，可反复修正直至 preview.ok。
        """
        preview = self.get_preview(intake_id)
        if preview is None:
            raise IntakeError(f"intake {intake_id} 不存在或已失效")
        member = preview.find_member(member_id)
        if member is None:
            raise IntakeError(f"成员 {member_id} 不存在")
        if not member.conflict_group:
            raise IntakeError(f"成员 {member_id} 不在任何冲突组中，无需修正")

        if drop:
            if os.path.isfile(member.staged_path):
                os.remove(member.staged_path)
            preview.members = [m for m in preview.members if m.member_id != member_id]
        else:
            if not new_name:
                raise IntakeError("重命名修正必须提供 new_name，或使用 drop=True 剔除")
            safe_new = os.path.basename(normalize_member_name(new_name))
            # 保留原目录部分，仅替换 basename
            dir_part = os.path.dirname(member.logical_path)
            new_logical = (
                safe_new if not dir_part else dir_part + "/" + safe_new
            )
            # 新名字不得与其余成员归一化后重名
            for other in preview.members:
                if other.member_id != member_id and other.logical_path == new_logical:
                    raise IntakeConflict(
                        f"新名字 {new_logical} 仍与成员 {other.member_id} 重名"
                    )
            member.logical_path = new_logical
            member.normalized_name = safe_new

        self._recompute(preview)
        self._persist_preview(preview)
        return preview

    # -- 阶段 3：发布（登记材料身份） --------------------------------------

    def commit_intake(self, intake_id: str) -> List[dict]:
        """
        校验通过后，把暂存成员发布为身份化材料。

        - 仍有冲突 / 容量超限 / 致命错误时拒绝发布；
        - 任一成员登记失败都会回滚已登记内容，暂存区与原材料保持不变，
          修正后可以重新 commit；
        - 成功后写入 committed.marker，记录 material_id 清单。
        """
        import json

        preview = self.get_preview(intake_id)
        if preview is None:
            raise IntakeError(f"intake {intake_id} 不存在或已失效")
        marker = os.path.join(preview.stage_dir, "committed.marker")
        if os.path.isfile(marker):
            with open(marker, "r", encoding="utf-8") as f:
                return json.load(f).get("entries", [])

        self._recompute(preview)
        if preview.error:
            raise IntakeError(f"该接收批次存在未恢复错误: {preview.error}")
        if preview.conflicts:
            raise IntakeConflict(
                f"仍有 {len(preview.conflicts)} 组归一化重名冲突未修正，拒绝发布"
            )
        if not preview.capacity_ok:
            raise CapacityExceeded(preview.capacity_reason or "超出容量限额")
        if preview.member_count == 0:
            raise IntakeError("没有可发布的材料成员")

        # 发布前最后一道实体校验：暂存文件必须存在且全部为普通文件
        for m in preview.members:
            if os.path.islink(m.staged_path) or not os.path.isfile(m.staged_path):
                raise MaterialAccessDenied(
                    f"成员 {m.member_id} 的暂存文件异常（缺失或被替换为链接）"
                )

        registered: List[dict] = []
        try:
            for m in preview.members:
                entry = self.store.register_material(
                    user=preview.user,
                    source_file=m.staged_path,
                    logical_name=m.normalized_name,
                    source_archive=m.source_archive,
                    archive_member=m.original_name,
                    move=False,
                    extra={"intake_id": intake_id, "logical_path": m.logical_path},
                )
                registered.append(entry)
        except Exception:
            # 回滚：删除本次已登记的材料，保证无半成品；暂存区原样保留
            for entry in registered:
                try:
                    self.store.remove_material(preview.user, entry["material_id"])
                except Exception:
                    pass
            raise

        with open(marker, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "intake_id": intake_id,
                    "user": preview.user,
                    "committed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "entries": registered,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        self._persist_preview(preview)
        return registered

    # -- 失败重试 / 清理 ----------------------------------------------------

    def retry_intake(self, intake_id: str) -> IntakePreview:
        """
        失败恢复：基于暂存区保留的原始材料重新执行接收流程。
        原始文件始终保留在 raw/ 中，因此可以安全重试。
        """
        preview = self.get_preview(intake_id)
        if preview is None:
            raise IntakeError(f"intake {intake_id} 不存在，无法重试")
        marker = os.path.join(preview.stage_dir, "committed.marker")
        if os.path.isfile(marker):
            raise IntakeError(f"intake {intake_id} 已成功发布，无需重试")
        return self.create_intake(preview.user, preview.raw_files, move_raw=False)

    def cleanup_intake(self, intake_id: str) -> None:
        """发布并核对完成后，清理暂存区（可选）。"""
        preview = self.get_preview(intake_id)
        if preview is None:
            return
        self._previews.pop(intake_id, None)
        if os.path.isdir(preview.stage_dir):
            shutil.rmtree(preview.stage_dir, ignore_errors=True)
