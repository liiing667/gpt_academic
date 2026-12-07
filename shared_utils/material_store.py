"""
material_store.py
=================

材料（用户上传 / 插件产出文件）的「身份化」存储与访问边界模块。

设计目标（对应安全需求）：

1. 每一份进入系统的材料都拥有稳定、唯一的 *材料身份 (material_id)*，
   分析插件与下载入口都必须通过该身份取文件，而不是直接信任调用方
   给出的路径。
2. 访问控制以「材料归属用户」为准，而不是以请求路径的字符串前缀为准。
   即使用户目录中存在指向另一用户文件的符号链接，解析 realpath 后也会被拒绝。
3. 所有取文件动作都会解析 *真实文件来源 (realpath)*，符号链接、硬链接
   逃逸、旧地址、导出副本均无法绕过访问边界。
4. 材料以只读实体文件 + 清单(manifest)的形式保存，清单记录材料的
   真实来源、校验和、来源归档条目等可审计信息。

本模块仅依赖 Python 标准库，便于在最小环境下独立测试。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# 异常类型
# ---------------------------------------------------------------------------


class MaterialError(Exception):
    """材料模块基础异常。"""


class MaterialNotFound(MaterialError):
    """材料身份不存在。"""


class MaterialAccessDenied(MaterialError):
    """访问被拒绝：跨用户、符号链接逃逸或材料未对该用户登记。"""


class MaterialTampered(MaterialError):
    """材料实体被篡改（校验和不一致 / 已被替换为符号链接等）。"""


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def sha256_of_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_within(child_real_path: str, parent_real_path: str) -> bool:
    """判断已归一化的 child 路径是否位于 parent 目录之内（含相等）。"""
    parent = os.path.abspath(parent_real_path)
    child = os.path.abspath(child_real_path)
    if child == parent:
        return True
    prefix = parent.rstrip(os.sep) + os.sep
    return child.startswith(prefix)


def path_contains_symlink(path: str, stop_at: str) -> bool:
    """
    检查从 stop_at 到 path 之间的任意一级路径组件是否为符号链接。
    用于发现「用户目录里的链接指向别处」的情况。
    """
    stop_at = os.path.abspath(stop_at)
    cur = os.path.abspath(path)
    while True:
        if os.path.islink(cur):
            return True
        if cur == stop_at:
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return False


# ---------------------------------------------------------------------------
# 材料存储
# ---------------------------------------------------------------------------


class MaterialStore:
    """
    基于用户目录 + JSON 清单的材料身份存储。

    目录布局::

        root/
          <user>/
            manifest.json             # 该用户的材料身份清单
            materials/<material_id>/<logical_name>   # 实体文件
    """

    MANIFEST_NAME = "manifest.json"
    MATERIAL_DIR = "materials"

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._locks: Dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()

    # -- 路径与锁 ----------------------------------------------------------

    def _user_dir(self, user: str) -> str:
        return os.path.join(self.root, user)

    def _manifest_path(self, user: str) -> str:
        return os.path.join(self._user_dir(user), self.MANIFEST_NAME)

    def _material_dir(self, user: str, material_id: str) -> str:
        return os.path.join(self._user_dir(user), self.MATERIAL_DIR, material_id)

    def _user_lock(self, user: str) -> threading.Lock:
        with self._global_lock:
            if user not in self._locks:
                self._locks[user] = threading.Lock()
            return self._locks[user]

    # -- 清单读写 ----------------------------------------------------------

    def _read_manifest(self, user: str) -> Dict[str, dict]:
        path = self._manifest_path(user)
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                return {}
        return data if isinstance(data, dict) else {}

    def _write_manifest(self, user: str, manifest: Dict[str, dict]) -> None:
        user_dir = self._user_dir(user)
        os.makedirs(user_dir, exist_ok=True)
        # 先写临时文件再原子替换，避免并发/崩溃损坏清单
        fd, tmp_path = tempfile.mkstemp(dir=user_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._manifest_path(user))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # -- 登记材料 ----------------------------------------------------------

    def register_material(
        self,
        user: str,
        source_file: str,
        logical_name: str,
        *,
        source_archive: Optional[str] = None,
        archive_member: Optional[str] = None,
        move: bool = False,
        extra: Optional[dict] = None,
    ) -> dict:
        """
        将一个已落盘的 *真实文件* 登记为该用户的材料。

        - source_file 必须是普通文件，且不能是符号链接；
        - 实体文件会被复制（或移动）到该用户的材料目录中，随后与来源路径解耦；
        - 返回登记后的材料条目（含 material_id、真实路径、校验和等）。
        """
        if not user or not isinstance(user, str):
            raise MaterialError("user 不能为空")
        if os.path.islink(source_file):
            raise MaterialAccessDenied(f"拒绝登记符号链接材料: {source_file}")
        if not os.path.isfile(source_file):
            raise MaterialNotFound(f"来源文件不存在或不是普通文件: {source_file}")

        # 解析真实来源，确保来源本身没有经过链接逃逸
        real_source = os.path.realpath(source_file)
        if os.path.islink(real_source) or not os.path.isfile(real_source):
            raise MaterialAccessDenied(f"来源真实路径异常: {source_file}")

        material_id = uuid.uuid4().hex
        material_dir = self._material_dir(user, material_id)
        os.makedirs(material_dir, exist_ok=True)
        # logical_name 只取 basename，防止目录穿越
        safe_name = os.path.basename(os.path.normpath(logical_name)) or material_id
        target_path = os.path.join(material_dir, safe_name)

        if move:
            shutil.move(real_source, target_path)
        else:
            shutil.copyfile(real_source, target_path)

        # 再校验目标实体：必须是普通文件且无链接，且仍在用户边界内
        if os.path.islink(target_path):
            raise MaterialTampered(f"材料实体是符号链接: {target_path}")
        real_target = os.path.realpath(target_path)
        if not is_within(real_target, os.path.realpath(self._user_dir(user))):
            raise MaterialAccessDenied(
                f"材料实体逃逸出用户材料目录: {target_path}"
            )

        entry = {
            "material_id": material_id,
            "owner": user,
            "logical_name": safe_name,
            "logical_path": logical_name,
            "physical_path": real_target,
            "size": os.path.getsize(real_target),
            "sha256": sha256_of_file(real_target),
            "source_archive": source_archive,
            "archive_member": archive_member,
            "source_realpath": real_source,
        }
        if extra:
            entry["extra"] = extra

        with self._user_lock(user):
            manifest = self._read_manifest(user)
            manifest[material_id] = entry
            self._write_manifest(user, manifest)
        return entry

    # -- 查询 --------------------------------------------------------------

    def list_materials(self, user: str) -> List[dict]:
        """列出该用户名下全部材料（仅返回该用户自己的）。"""
        with self._user_lock(user):
            manifest = self._read_manifest(user)
        return list(manifest.values())

    def get_entry(self, user: str, material_id: str) -> dict:
        with self._user_lock(user):
            manifest = self._read_manifest(user)
        entry = manifest.get(material_id)
        if entry is None:
            raise MaterialNotFound(
                f"材料 {material_id} 不属于用户 {user} 或不存在"
            )
        if entry.get("owner") != user:
            # 即便 id 撞上其他用户清单，也严格拒绝
            raise MaterialAccessDenied(f"材料 {material_id} 归属校验失败")
        return entry

    # -- 身份化取文件（分析插件 & 下载入口共用） ---------------------------

    def resolve_material(
        self, user: str, material_id: str, *, verify_checksum: bool = True
    ) -> str:
        """
        按 *材料身份* 取文件，返回可安全读取的真实实体路径。

        校验链：
        1. 材料必须登记在该用户名下（owner 匹配）；
        2. 实体路径必须仍位于该用户材料目录内；
        3. 路径上任何一级都不允许是符号链接；
        4. 实体必须是普通文件，且（可选）sha256 与清单一致。

        任何一环失败都抛出 MaterialAccessDenied / MaterialTampered，
        从而杜绝链接、旧地址或导出副本绕过访问边界。
        """
        entry = self.get_entry(user, material_id)
        physical = entry["physical_path"]
        user_real_root = os.path.realpath(self._user_dir(user))

        # 1. 当前路径可能已被外部替换成链接
        if os.path.islink(physical):
            raise MaterialTampered(f"材料实体已被替换为符号链接: {physical}")
        if not os.path.isfile(physical):
            raise MaterialNotFound(f"材料实体缺失: {physical}")

        # 2. 解析真实来源并确认仍在用户边界内
        real_physical = os.path.realpath(physical)
        if not is_within(real_physical, user_real_root):
            raise MaterialAccessDenied(
                f"材料真实来源越界: {real_physical} 不在 {user_real_root} 内"
            )

        # 3. 路径上不允许任何符号链接组件
        if path_contains_symlink(os.path.dirname(physical), user_real_root):
            raise MaterialAccessDenied(
                f"材料路径包含符号链接组件，拒绝访问: {physical}"
            )

        # 4. 校验和
        if verify_checksum:
            current_sum = sha256_of_file(real_physical)
            if current_sum != entry.get("sha256"):
                raise MaterialTampered(
                    f"材料校验和不一致，疑似被篡改: {material_id}"
                )
        return real_physical

    def open_material(self, user: str, material_id: str, mode: str = "rb"):
        """按身份打开材料，返回文件对象。插件/下载入口都应使用它。"""
        path = self.resolve_material(user, material_id)
        return open(path, mode)

    def read_material(self, user: str, material_id: str) -> bytes:
        """按身份读取材料字节内容。"""
        with self.open_material(user, material_id, "rb") as f:
            return f.read()

    # -- 路径反查（处理调用方直接给路径的旧调用） --------------------------

    def resolve_path_for_user(self, user: str, path: str) -> str:
        """
        当调用方只提供文件路径（旧地址 / 导出副本 / 用户目录内路径）时，
        不做字符串前缀授权，而是：
          1. 解析 realpath，拒绝任何符号链接；
          2. 要求真实来源位于该用户材料边界内；
          3. 在该用户的材料清单中按 physical_path 反查材料身份；
          4. 只有命中本用户登记的材料，才走完整校验链放行。

        找不到对应身份则抛 MaterialAccessDenied。
        """
        if not path or not os.path.exists(path):
            raise MaterialNotFound(f"路径不存在: {path}")
        if os.path.islink(path):
            raise MaterialAccessDenied(f"拒绝通过符号链接访问: {path}")
        real_path = os.path.realpath(path)
        user_real_root = os.path.realpath(self._user_dir(user))
        if not is_within(real_path, user_real_root):
            raise MaterialAccessDenied(
                f"路径真实来源不在本用户材料边界内: {real_path}"
            )
        if path_contains_symlink(os.path.dirname(path), user_real_root):
            raise MaterialAccessDenied(f"路径含符号链接组件: {path}")

        with self._user_lock(user):
            manifest = self._read_manifest(user)
        for entry in manifest.values():
            if os.path.realpath(entry["physical_path"]) == real_path:
                # 命中身份后仍走完整校验链
                return self.resolve_material(user, entry["material_id"])
        raise MaterialAccessDenied(
            f"该文件未登记为用户 {user} 的材料，拒绝访问: {path}"
        )

    # -- 维护 ---------------------------------------------------------------

    def remove_material(self, user: str, material_id: str) -> None:
        with self._user_lock(user):
            manifest = self._read_manifest(user)
            entry = manifest.pop(material_id, None)
            if entry is None:
                raise MaterialNotFound(
                    f"材料 {material_id} 不属于用户 {user} 或不存在"
                )
            material_dir = self._material_dir(user, material_id)
            if os.path.isdir(material_dir):
                shutil.rmtree(material_dir, ignore_errors=True)
            self._write_manifest(user, manifest)
