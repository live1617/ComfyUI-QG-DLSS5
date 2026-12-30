import { app } from "../../scripts/app.js";

// QG DLSS5 前端显示层：
// 1. 所有下拉控件的 widget.value 始终保存稳定内部键（工作流 JSON 与语言无关）。
// 2. 通过 ComfyUI 官方 widget.options.getOptionLabel 按当前语言返回显示文本；
//    Canvas 的 ComboWidget 与 Vue 的 WidgetSelect 都走这一接口，下拉菜单与当前值同步本地化。
// 3. document.documentElement.lang 由 ComfyUI 官方 syncDocumentLanguage() 维护，
//    监听其变化即可在切换中/英文时实时刷新显示。

const NODE_TYPES = new Set([
  "QG_DLSS5EnhanceVideo",
  "QG_DLSS5InterpolateFrames",
  "QG_DLSS5DLSSGInterpolate",
]);
const AUTO_WIDGETS = new Set(["frame_count"]);
const ALL_FRAMES_LABEL = { zh: "全部帧", en: "All Frames" };

// 稳定内部键 -> 显示文本（存量历史标签在加载时迁移为稳定键，之后仅显示层随语言变化）
const OPTION_LABELS = {
  zh: {
    multi_frame: { "2x": "2 倍", "3x": "3 倍", "4x": "4 倍", "5x": "5 倍", "6x": "6 倍" },
    scale: { "2x": "2 倍", "4x": "4 倍" },
    upscaling_mode: {
      "1x": "1 倍（DLAA / 原生）",
      "1.5x": "1.5 倍（高质量）",
      "1.724x": "1.724 倍（均衡）",
      "2x": "2 倍（高性能）",
      "3x": "3 倍（极致性能）",
    },
    nr_preset: { default: "默认", preset_1: "预设一", preset_2: "预设二", preset_3: "预设三" },
    nr_style: { default: "默认", natural: "自然", cinematic: "电影" },
    dlss_model_preset: { default: "默认", j: "柔和", k: "较柔和", l: "标准", m: "细节增强" },
    motion: { auto: "自动", flow: "光流", off: "关闭" },
    encoder: {
      auto: "自动（硬件编码优先）",
      nvenc: "硬件编码（NVENC）",
      x264: "软件编码（x264）",
    },
    guidance: {
      off: "关闭（自行估计运动）",
      flow: "光流",
      depth: "深度",
      flow_depth: "光流 + 深度",
    },
    flow_backend: {
      auto: "自动（优先硬件光流）",
      nvof: "硬件光流（NVOFA）",
      dis: "软件光流（OpenCV DIS）",
    },
    flow_perf: { balanced: "均衡", quality: "高质量", fast: "快速" },
  },
  en: {
    multi_frame: { "2x": "2x", "3x": "3x", "4x": "4x", "5x": "5x", "6x": "6x" },
    scale: { "2x": "2x", "4x": "4x" },
    upscaling_mode: {
      "1x": "1x (DLAA / Native)",
      "1.5x": "1.5x (Quality)",
      "1.724x": "1.724x (Balanced)",
      "2x": "2x (Performance)",
      "3x": "3x (Ultra Performance)",
    },
    nr_preset: { default: "Default", preset_1: "Preset #1", preset_2: "Preset #2", preset_3: "Preset #3" },
    nr_style: { default: "Default", natural: "Natural", cinematic: "Cinematic" },
    dlss_model_preset: {
      default: "Default",
      j: "J (Soft)",
      k: "K (Softer)",
      l: "L (Standard)",
      m: "M (Detail)",
    },
    motion: { auto: "Auto", flow: "Optical Flow", off: "Off" },
    encoder: {
      auto: "Auto (NVENC Preferred)",
      nvenc: "Hardware (NVENC)",
      x264: "Software (x264)",
    },
    guidance: {
      off: "Off (Self-estimated Motion)",
      flow: "Optical Flow",
      depth: "Depth",
      flow_depth: "Optical Flow + Depth",
    },
    flow_backend: {
      auto: "Auto (NVOFA Preferred)",
      nvof: "Hardware (NVOFA)",
      dis: "Software (OpenCV DIS)",
    },
    flow_perf: { balanced: "Balanced", quality: "Quality", fast: "Fast" },
  },
};

// 存量工作流中历史英文标签 / 过渡期中文标签 -> 稳定内部键（仅用于显示归一化）
const LEGACY_EXTRA = {
  upscaling_mode: {
    "1x（DLAA / 原生）": "1x",
    "1 倍（原生抗锯齿）": "1x",
    "1.5x（Quality）": "1.5x",
    "1.724x（Balanced）": "1.724x",
    "2x（Performance）": "2x",
    "3x（Ultra Performance）": "3x",
  },
  nr_preset: { Default: "default", "Preset #1": "preset_1", "Preset #2": "preset_2", "Preset #3": "preset_3" },
  nr_style: { Default: "default", Natural: "natural", Cinematic: "cinematic" },
  dlss_model_preset: {
    Default: "default",
    J: "j",
    K: "k",
    L: "l",
    M: "m",
  },
  motion: { Auto: "auto", "Optical Flow": "flow", Off: "off" },
  encoder: {
    "自动（NVENC 优先）": "auto",
    "Auto (NVENC Preferred)": "auto",
    NVENC: "nvenc",
    "Hardware (NVENC)": "nvenc",
    libx264: "x264",
    "Software (x264)": "x264",
  },
  guidance: {
    "关闭（DLSSG 自行估计）": "off",
    "关闭（常量深度 0.5 + 零运动）": "off",
    "Off (Self-estimated Motion)": "off",
    "Optical Flow": "flow",
    Depth: "depth",
    "Optical Flow + Depth": "flow_depth",
  },
  flow_backend: {
    "自动（优先 NVOFA）": "auto",
    "Auto (NVOFA Preferred)": "auto",
    "硬件 NVOFA": "nvof",
    "Hardware (NVOFA)": "nvof",
    "OpenCV DIS": "dis",
    DIS: "dis",
    "Software (OpenCV DIS)": "dis",
  },
  flow_perf: { Balanced: "balanced", Quality: "quality", Fast: "fast" },
};

const LEGACY_TABLES = {};
for (const [name, table] of Object.entries(OPTION_LABELS.zh)) {
  const rev = {};
  for (const [key, label] of Object.entries(table)) rev[label] = key;
  LEGACY_TABLES[name] = { ...rev, ...(LEGACY_EXTRA[name] || {}) };
}

// 全角/半角括号、空格与大小写差异归一化，兼容存量工作流中的各类历史标签变体
function normalizeOptionText(value) {
  return String(value)
    .trim()
    .toLowerCase()
    .replace(/（/g, "(")
    .replace(/）/g, ")")
    .replace(/\s+/g, "");
}
const LEGACY_NORMALIZED = {};
for (const [name, table] of Object.entries(LEGACY_TABLES)) {
  const map = {};
  for (const [label, key] of Object.entries(table)) map[normalizeOptionText(label)] = key;
  LEGACY_NORMALIZED[name] = map;
}

function currentLang() {
  const lang = (document.documentElement.lang || "").toLowerCase();
  if (lang.startsWith("zh")) return "zh";
  return "en";
}

function canonicalKey(name, value) {
  const str = String(value);
  const table = OPTION_LABELS.zh[name];
  if (table && Object.prototype.hasOwnProperty.call(table, str)) return str;
  const legacy = LEGACY_TABLES[name];
  if (legacy && Object.prototype.hasOwnProperty.call(legacy, str)) return legacy[str];
  const norm = LEGACY_NORMALIZED[name];
  if (norm) {
    const key = norm[normalizeOptionText(str)];
    if (key !== undefined) return key;
  }
  return null;
}

// 仅迁移命中历史标签图的值；已是稳定内部键时完全不动（语言切换不改写工作流）
function migrateLegacyValues(node) {
  if (!node?.comfyClass?.startsWith("QG_DLSS5")) return;
  for (const widget of node.widgets ?? []) {
    if (!OPTION_LABELS.zh[widget.name] || widget.value === undefined) continue;
    const key = canonicalKey(widget.name, widget.value);
    if (key !== null && key !== String(widget.value)) {
      widget.value = key;
    }
  }
}

function labelFor(name, value, lang = currentLang()) {
  const key = canonicalKey(name, value);
  if (key !== null) {
    return OPTION_LABELS[lang]?.[name]?.[key] ?? OPTION_LABELS.en[name]?.[key] ?? String(value);
  }
  return String(value);
}

function patchOptionLabels(node) {
  if (!node?.comfyClass?.startsWith("QG_DLSS5")) return;
  migrateLegacyValues(node);
  for (const widget of node.widgets ?? []) {
    const options = widget.options;
    if (!options || !OPTION_LABELS.zh[widget.name]) continue;
    if (options.values == null) continue;
    if (options.__qgI18nPatched) continue;
    options.__qgI18nPatched = true;
    const previous = typeof options.getOptionLabel === "function" ? options.getOptionLabel : null;
    options.__qgOriginalGetOptionLabel = previous;
    options.getOptionLabel = (value) => {
      const key = canonicalKey(widget.name, value);
      if (key !== null) return labelFor(widget.name, key);
      return previous ? previous(value) : String(value);
    };
  }
}

// frame_count=0 时画布显示「全部帧」/「All Frames」，存储值仍为 0
function patchAutoLabels(node) {
  if (!NODE_TYPES.has(node.comfyClass)) return;
  for (const widget of node.widgets ?? []) {
    if (!AUTO_WIDGETS.has(widget.name) || widget.__qgAutoLabel) continue;
    const originalDraw = widget.draw;
    if (typeof originalDraw !== "function") continue;
    widget.__qgAutoLabel = true;
    widget.draw = function (ctx, ...args) {
      if (Number(this.value) !== 0) return originalDraw.call(this, ctx, ...args);
      const originalFillText = ctx.fillText;
      ctx.fillText = function (text, ...rest) {
        const shown = /^0(?:\.0+)?$/.test(String(text))
          ? ALL_FRAMES_LABEL[currentLang()]
          : text;
        return originalFillText.call(this, shown, ...rest);
      };
      try {
        return originalDraw.call(this, ctx, ...args);
      } finally {
        ctx.fillText = originalFillText;
      }
    };
  }
}

function patchAllNodes() {
  for (const node of app.graph?.nodes ?? []) {
    patchOptionLabels(node);
    patchAutoLabels(node);
  }
}

let refreshTimer = null;
function scheduleLanguageRefresh() {
  if (refreshTimer) clearTimeout(refreshTimer);
  refreshTimer = setTimeout(() => {
    refreshTimer = null;
    // 替换 values 数组引用以触发 Vue 的下拉选项重算，同时刷新 Canvas 绘制
    for (const node of app.graph?.nodes ?? []) {
      for (const widget of node.widgets ?? []) {
        const options = widget.options;
        if (options?.__qgI18nPatched && Array.isArray(options.values)) {
          options.values = [...options.values];
        }
      }
      node.setDirty?.(true, true);
      node.graph?.list_of_graphcanvas?.forEach((c) => c.setDirty?.(true, true));
    }
    patchAllNodes();
    // 官方刷新路径兜底：确保 Vue 节点定义中的 combo 显示文本也重新渲染
    if (typeof app.refreshComboInNodes === "function") {
      Promise.resolve(app.refreshComboInNodes())
        .then(() => patchAllNodes())
        .catch(() => {});
    }
  }, 60);
}

if (typeof MutationObserver !== "undefined") {
  new MutationObserver((records) => {
    if (records.some((r) => r.attributeName === "lang")) scheduleLanguageRefresh();
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
}

app.registerExtension({
  name: "QG.DLSS5.WidgetLabels",
  nodeCreated(node) {
    patchOptionLabels(node);
    patchAutoLabels(node);
  },
  loadedGraphNode(node) {
    patchOptionLabels(node);
    patchAutoLabels(node);
  },
});
