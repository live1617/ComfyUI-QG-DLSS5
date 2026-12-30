# -*- coding: utf-8 -*-
"""在本机查找并校验 DLSS 5 原生运行时。

本插件不下载、不打包任何第三方运行时二进制，只做两件事：
1. 按约定顺序定位运行时目录：
   设置节点 runtime_dir → 环境变量 → config.json →
   ComfyUI models 目录（内置 models 与 extra_model_paths 外挂 models 下的 DLSS5）→
   插件自带 runtime → 自动发现已安装的 DLSS 5 Visual Enhancer；
2. 校验目录里必需的文件是否齐全。
"""
from __future__ import annotations

import json
import os
import string
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PACKAGE_ROOT / "config.json"

RUNTIME_ENVS = ("QG_DLSS5_RUNTIME_DIR", "DLSS5_RUNTIME_DIR")

# worker 必须是这个文件名：签名片段的调用约定会检查模块名。
WORKER_NAME = "nvngx.dll"

REQUIRED_RUNTIME_FILES = (
    WORKER_NAME,
    "dxgi.dll",
    "renodx-dlss5.addon64",
    "nvngx_dlss.dll",
    "nvngx_dlssnr.dll",
)

MODELS_SUBDIRS = ("DLSS5", "DLSS.5.Visual.Enhancer")

SETUP_HINT = (
    f"请把 DLSS 5 运行时（{WORKER_NAME}、{'、'.join(REQUIRED_RUNTIME_FILES[1:])}）"
    "放到 ComfyUI 的 models/DLSS5/runtime 目录（含外部挂载的 models 目录），"
    "或在设置节点的 runtime_dir 里填运行时目录，"
    "或运行 tools/register_runtime.py 写入 config.json，"
    "或设置环境变量 QG_DLSS5_RUNTIME_DIR。"
)


class RuntimeMissing(RuntimeError):
    """运行时缺失或文件不完整。"""


@dataclass(frozen=True, slots=True)
class RuntimeLayout:
    """一次渲染会话需要的运行时文件位置。"""

    root: Path
    config: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def worker(self) -> Path:
        return self.root / WORKER_NAME

    @property
    def addon(self) -> Path:
        return self.root / "renodx-dlss5.addon64"

    @property
    def neural_runtime(self) -> Path:
        return self.root / "nvngx_dlssnr.dll"

    @property
    def reshade_log(self) -> Path:
        return self.root / "ReShade.log"

    def validate(self) -> "RuntimeLayout":
        missing = [
            str(self.root / name)
            for name in REQUIRED_RUNTIME_FILES
            if not (self.root / name).is_file()
        ]
        if missing:
            raise RuntimeMissing(
                f"DLSS 5 运行时目录 {self.root} 不完整，缺少以下文件：\n  "
                + "\n  ".join(missing)
                + "\n\n"
                + SETUP_HINT
            )
        return self


def read_config() -> dict:
    if not CONFIG_FILE.is_file():
        return {}
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeMissing(f"{CONFIG_FILE} 不是可读的 JSON：{exc}") from exc
    return data if isinstance(data, dict) else {}


def write_config(runtime_dir: str | os.PathLike[str]) -> Path:
    """把运行时目录写入 config.json，供后续会话自动发现。"""
    payload = {"runtime_dir": str(Path(runtime_dir).expanduser().resolve())}
    CONFIG_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return CONFIG_FILE


def _add_unique(paths: list[Path], seen: set[str], value: str | os.PathLike[str]) -> None:
    try:
        candidate = Path(value).expanduser()
    except (OSError, ValueError):
        return
    key = str(candidate).replace("\\", "/").rstrip("/").lower()
    if key and key not in seen:
        seen.add(key)
        paths.append(candidate)


def _extra_yaml_model_roots(yaml_path: Path) -> list[Path]:
    """解析 extra_model_paths.yaml，推导外挂的 models 根目录。

    独立工具进程里 folder_paths 还没有加载外挂配置，需要自己读一遍 YAML；
    这里只读文件推导目录，不修改 ComfyUI 的全局状态。
    """
    try:
        import yaml
    except Exception:
        return []
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    yaml_dir = yaml_path.parent
    roots: list[Path] = []
    for section in data.values():
        if not isinstance(section, dict):
            continue
        base_dir: Path | None = None
        base_value = section.get("base_path")
        if isinstance(base_value, str) and base_value.strip():
            expanded = os.path.expandvars(os.path.expanduser(base_value.strip()))
            if os.path.isabs(expanded):
                base_dir = Path(os.path.normpath(expanded))
            else:
                base_dir = Path(os.path.normpath(os.path.join(str(yaml_dir), expanded)))
        for key, value in section.items():
            if key in ("base_path", "is_default") or not isinstance(value, str):
                continue
            for line in value.splitlines():
                entry = line.strip()
                if not entry:
                    continue
                if base_dir is not None:
                    full = os.path.join(str(base_dir), entry)
                elif os.path.isabs(entry):
                    full = entry
                else:
                    full = os.path.join(str(yaml_dir), entry)
                parent = Path(os.path.normpath(full)).parent
                roots.append(parent)
    return roots


def _model_roots() -> list[Path]:
    """收集内置 models 目录与外部挂载的 models 目录（去重保序）。

    来源：
    - 已导入的 folder_paths：真实 ComfyUI 进程中已合并 extra_model_paths 的全部路径，
      对每个模型类别路径取父目录即其 models 根（内置为 ComfyUI/models，
      外挂如 E:/ComfyUI/models、F:/models）；
    - ComfyUI 目录下的 extra_model_paths.yaml：覆盖独立工具/测试进程里
      folder_paths 尚未加载外挂配置的情况。
    """
    roots: list[Path] = []
    seen: set[str] = set()
    folder_paths = None
    comfy_base: Path | None = None
    try:
        import folder_paths as fp  # type: ignore
        folder_paths = fp
    except Exception:
        folder_paths = None

    if folder_paths is not None:
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            _add_unique(roots, seen, models_dir)
        base_path = getattr(folder_paths, "base_path", None)
        base_norm = os.path.normcase(os.path.normpath(base_path)) if base_path else None
        if base_path:
            comfy_base = Path(base_path)
        table = getattr(folder_paths, "folder_names_and_paths", {}) or {}
        for name, entry in table.items():
            if name in ("custom_nodes", "datasets"):
                continue
            try:
                paths = entry[0]
            except (TypeError, IndexError):
                continue
            for path in paths:
                parent = os.path.dirname(os.path.normpath(str(path)))
                if not parent:
                    continue
                if base_norm and os.path.normcase(os.path.normpath(parent)) == base_norm:
                    continue
                _add_unique(roots, seen, parent)

    if comfy_base is None:
        # 独立工具 / 测试进程里可能还没导入 folder_paths：按插件安装位置
        # （<ComfyUI>/custom_nodes/<插件>）向上定位 ComfyUI 根。
        for parent in PACKAGE_ROOT.parents[:3]:
            try:
                if (parent / "folder_paths.py").is_file() and (parent / "models").is_dir():
                    comfy_base = parent
                    break
            except OSError:
                continue

    if comfy_base is not None:
        models_dir = comfy_base / "models"
        try:
            if models_dir.is_dir():
                _add_unique(roots, seen, models_dir)
        except OSError:
            pass
        for yaml_name in ("extra_model_paths.yaml", "extra_model_paths.yml"):
            yaml_path = comfy_base / yaml_name
            try:
                exists = yaml_path.is_file()
            except OSError:
                exists = False
            if exists:
                for parent in _extra_yaml_model_roots(yaml_path):
                    _add_unique(roots, seen, parent)
    return roots


def _runtime_roots(path: Path) -> list[Path]:
    """允许用户填 models 目录、DLSS5 目录、应用根目录、bin/runtime 或 runtime 本身。"""
    roots = [path, path / "runtime", path / "bin" / "runtime"]
    for sub in MODELS_SUBDIRS:
        roots.extend((path / sub, path / sub / "runtime", path / sub / "bin" / "runtime"))
    return roots


def _first_valid_root(path: Path) -> Path | None:
    for candidate in _runtime_roots(path):
        try:
            if (candidate / WORKER_NAME).is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _iter_installed_apps():
    """在常见安装位置浅层扫描 DLSS 5 Visual Enhancer。"""
    roots: list[Path] = []
    for letter in string.ascii_uppercase:
        drive = Path(f"{letter}:/")
        try:
            if drive.exists():
                roots.append(drive)
        except OSError:
            continue
    for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        value = os.environ.get(env_name)
        if not value:
            continue
        base = Path(value)
        if base.is_dir():
            roots.append(base)
            programs = base / "Programs"
            if programs.is_dir():
                roots.append(programs)

    seen: set[str] = set()
    for root in roots:
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            lowered = entry.name.lower()
            if "dlss" not in lowered or (
                "enhancer" not in lowered and "visual" not in lowered
            ):
                continue
            key = str(entry).lower()
            if key in seen:
                continue
            seen.add(key)
            yield entry


def _candidates(override: str | os.PathLike[str] | None, config: dict) -> tuple[list[Path], bool]:
    """返回候选路径列表；第二个值表示是否由用户显式指定。"""
    if override:
        return [Path(override).expanduser()], True
    candidates: list[Path] = []
    for env_name in RUNTIME_ENVS:
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value).expanduser())
    configured = config.get("runtime_dir")
    if configured:
        candidates.append(Path(configured).expanduser())
    for models_root in _model_roots():
        for sub in MODELS_SUBDIRS:
            candidates.append(models_root / sub)
    candidates.append(PACKAGE_ROOT / "runtime")
    candidates.extend(_iter_installed_apps())
    return candidates, False


def find_runtime(override: str | os.PathLike[str] | None = None) -> RuntimeLayout:
    """按「设置节点 → 环境变量 → config.json → models 目录（内置/外挂）→ 插件内置 → 自动发现」查找运行时。"""
    config = read_config()
    candidates, explicit = _candidates(override, config)
    searched: list[str] = []
    for candidate in candidates:
        searched.append(str(candidate))
        root = _first_valid_root(candidate)
        if root is None:
            continue
        if explicit and root != candidate.expanduser().resolve():
            # 明确指定也允许指向安装根目录，但最终返回真实的 runtime 目录。
            pass
        return RuntimeLayout(root=root, config=config).validate()

    raise RuntimeMissing(
        "未找到 DLSS 5 运行时。已搜索：\n  "
        + "\n  ".join(searched or ["（没有可用的候选路径）"])
        + "\n\n"
        + SETUP_HINT
    )
