# PDF 合同文本对比系统计划书

## 一、项目背景

当前业务中存在大量合同 PDF 对比需求，包括电子 PDF、扫描件 PDF、签章版 PDF、附件扫描件等。传统逐页比对或像素比对容易受到页码变化、段落漂移、排版差异、印章签名、OCR 误差等因素影响，导致误报较多。

本项目目标是实现一个面向合同场景的 PDF 对 PDF 对比系统，不简单按页码逐页对比，而是尽可能按“合同条款、段落块、附件块、表格块”等业务内容单元进行对齐和分析，最终输出可供人工复核的差异清单。

## 二、核心目标

1. 支持两份 PDF 合同输入。
2. 自动识别每一页是文本型、扫描型还是混合型。
3. 将 PDF 内容统一转成结构化文本块。
4. 基于条款号、标题、锚点、文本相似度进行内容块对齐。
5. 解决页面漂移问题，不默认第 N 页必须对应第 N 页。
6. 对疑似差异块进行 LLM 或 VLM 分析。
7. 输出差异类型、严重程度、差异说明、页码位置、置信度。
8. 支持缓存 OCR、VLM、LLM 结果，提升重复测试效率。
9. 形成 JSON、Excel、可视化截图或批注报告等输出。

## 三、适用场景

本系统主要面向以下 PDF 对 PDF 场景：

| 场景 | 示例 | 推荐路线 |
|---|---|---|
| 文本 PDF vs 文本 PDF | 两份电子合同 PDF | 文本提取 + 条款块对齐 + LLM |
| 扫描 PDF vs 扫描 PDF | 两份扫描盖章合同 | OCR + 锚点块对齐 + VLM 兜底 |
| 文本 PDF vs 扫描 PDF | 一份电子版，一份扫描签章版 | 一侧文本提取，一侧 OCR，统一结构化 |
| 混合型 PDF vs 混合型 PDF | 正文电子 PDF，附件为扫描件 | 页级识别，不同页面走不同解析路线 |

## 四、总体技术路线

系统不采用单纯“逐页 VLM 全量比对”的方式，而采用分层架构：

```text
PDF1 / PDF2
-> 页级文件类型识别
-> 文本/OCR/图像内容获取
-> 统一结构化文本块
-> 锚点与条款块生成
-> 块级对齐与页面漂移处理
-> 差异候选生成
-> LLM/VLM 语义判断
-> 置信度合并
-> JSON / Excel / 报告输出
```

核心原则：

```text
能按条款比，就不要按页比；
能用文本判断，就不要全页 VLM；
只有低置信、扫描件、表格、图片区域才交给 VLM。
```

## 五、技术选型

| 模块 | 技术 |
|---|---|
| PDF 文本提取 | PyMuPDF |
| PDF 页面渲染 | PyMuPDF |
| OCR | Qwen3-VL 或其他 VLM OCR |
| 图像处理 | Pillow、numpy |
| 文本相似度 | difflib、SequenceMatcher |
| LLM 语义判断 | Qwen 文本模型 |
| VLM 图像复核 | Qwen3-VL |
| JSON 输出 | Python json |
| Excel 输出 | openpyxl |
| 配置管理 | YAML |
| 缓存 | 本地 JSON 文件，后续可扩展 Redis |
| 日志 | logging 标准库 |

## 六、核心数据结构

建议统一使用 `DocumentBlock` 和 `ClauseBlock`。

```python
@dataclass
class DocumentBlock:
    block_id: str
    source_file: str
    source_type: str          # pdf_text / pdf_ocr / image
    page: int
    type: str                 # paragraph / title / table / image / footer
    text: str
    raw_text: str
    bbox: list | None = None
    bbox_source: str | None = None   # pymupdf / ocr / vlm / estimated
    confidence: float | None = None
    text_quality: str | None = None  # good / weak / garbled / empty
```

```python
@dataclass
class ClauseBlock:
    clause_id: str
    source_file: str
    clause_no: str | None
    title: str | None
    text: str
    source_blocks: list[str]
    page_start: int
    page_end: int
    bbox_list: list
    anchor_type: str | None = None
    confidence: float | None = None
```

最终差异结果建议包含两个置信度：

```python
@dataclass
class DiffResult:
    diff_id: str
    diff_type: str
    severity: str
    summary: str
    details: list[dict]
    left_text: str
    right_text: str
    left_pages: list[int]
    right_pages: list[int]
    match_confidence: float
    diff_confidence: float
    need_human_review: bool
```

## 七、模块设计

### 1. 页级文件识别层

不要只判断整个 PDF 是文本型还是扫描型，而是逐页判断。

输出示例：

```json
{
  "file_path": "contract_a.pdf",
  "page_count": 20,
  "pdf_type": "mixed",
  "pages": [
    {
      "page": 1,
      "text_extractable": true,
      "text_quality": "good",
      "recommended_parser": "pymupdf_text"
    },
    {
      "page": 15,
      "text_extractable": false,
      "text_quality": "empty",
      "recommended_parser": "ocr"
    }
  ]
}
```

判断规则：

1. PyMuPDF 抽取页面文字。
2. 如果文字长度超过阈值，且乱码比例低，则认为是文本型页面。
3. 如果文字为空或明显乱码，则认为需要 OCR。
4. 同一 PDF 中既有文本页又有扫描页，则标记为 mixed。

### 2. 内容获取层

针对不同页面走不同路线：

```text
文本型页面：
PyMuPDF 提取 text + bbox

扫描型页面：
渲染为图片 -> OCR -> text + bbox

异常页面：
直接保留页面图片，后续交给 VLM
```

这里 `bbox` 很重要，后续用于：

1. 差异定位。
2. 局部裁剪。
3. Excel 页码和区域说明。
4. 报告截图。
5. VLM 局部复核。

### 3. 文本归一化层

归一化目标是减少无意义差异。

处理内容包括：

1. 去除页码。
2. 去除页眉页脚。
3. 合并异常换行。
4. 统一全角半角。
5. 统一中文标点。
6. 去除多余空格。
7. 过滤目录页码。
8. 保留金额、日期、百分比等关键字段原貌。

### 4. 锚点识别层

锚点分为强锚点和弱锚点。

强锚点：

```text
第一条、第二条、第十九条
一、二、三、
1.1、19.3
附件1、附件6
```

弱锚点：

```text
合同价款
付款方式
保修范围
工程量清单
附件标题
表格标题
```

强锚点优先用正则识别，弱锚点可以结合文本相似度或 LLM 判断。

### 5. 条款块生成层

系统不直接按页面对比，而是把内容组织成条款块：

```text
锚点标题
+ 后续正文段落
+ 表格块
+ 附件内容
= ClauseBlock
```

如果没有明显条款号，则按段落块、标题块、表格块生成较小的内容单元。

### 6. 块级对齐层

核心是不按页码对齐，而是按内容对齐。

匹配信号包括：

1. 条款编号是否一致。
2. 标题是否相似。
3. 正文文本相似度。
4. 前后锚点是否一致。
5. 附件编号是否一致。
6. 表格标题是否一致。
7. 当前文档位置是否接近。

匹配结果示例：

```json
{
  "left_clause_id": "pdf1_clause_019",
  "right_clause_id": "pdf2_clause_021",
  "match_type": "clause_no_title_match",
  "match_score": 0.92,
  "match_confidence": 0.9
}
```

### 7. 页面漂移处理

页面漂移的根本原因是用页码做对齐单元。

解决方式：

```text
不问 PDF1 第5页是否等于 PDF2 第5页；
而问“第十九条”在两份 PDF 中是否都存在，内容是否一致。
```

对于文本型 PDF，可以使用全文序列对齐：

```python
SequenceMatcher(None, blocks1, blocks2)
```

识别：

```text
equal：一致块
replace：疑似修改
insert：新增块
delete：缺失块
```

对于扫描件，可采用：

```text
OCR 锚点切割
+ 动态滑动窗口
+ VLM 兜底
```

动态位移示例：

```python
current_offset = 0
for i, page1 in enumerate(pages1):
    center = i + current_offset
    best_j = find_best_match(page1, pages2, center=center, window=2)
    current_offset = best_j - i
```

### 8. 差异候选生成

块级对齐后生成差异候选：

| 类型 | 含义 |
|---|---|
| missing_in_right | 右侧 PDF 缺失 |
| extra_in_right | 右侧 PDF 新增 |
| modified | 两侧内容疑似修改 |
| low_confidence_match | 匹配低置信 |
| table_changed | 表格内容变化 |
| image_region_changed | 图片区域变化 |

对于重复分页表格，例如“附件6 工程量清单”被 OCR 切成多块，应合并成一个业务差异，避免 Excel 输出几十条重复记录。

## 八、LLM 与 VLM 使用策略

### LLM 适用场景

当文本可靠时，优先使用 LLM：

```text
文本型 PDF
OCR 置信度较高
普通合同条款
金额、日期、付款条件、违约责任等语义差异
```

LLM 输入包括：

1. 左侧条款文本。
2. 右侧条款文本。
3. 匹配置信度。
4. 抽取出的关键字段证据。
5. 业务规则 prompt。

LLM 输出：

```json
{
  "is_different": true,
  "difference_type": "付款条件变化",
  "severity": "high",
  "summary": "付款比例由80%调整为70%。",
  "field_differences": [],
  "need_human_review": true,
  "diff_confidence": 0.88
}
```

### VLM 适用场景

以下情况走 VLM：

1. OCR 置信度低。
2. 文本提取乱码。
3. 表格复杂。
4. 图片、签章、手写内容。
5. 块级匹配低置信。
6. 需要复核局部区域。

VLM 不一定看整页，可以裁剪 bbox 区域：

```python
clip = fitz.Rect(x0, y0, x1, y1)
pix = page.get_pixmap(clip=clip)
```

裁剪时应加 padding：

```text
左右扩展 30-60 px
上下扩展 1-2 行高度
最小高度不低于 120 px
```

避免模型只看到一个孤立数字，缺少上下文。

## 九、业务规则设计

硬编码规则不再作为最终判断层，而是改成“证据层”。

原方案：

```text
规则检查 -> 直接判断差异
```

新方案：

```text
轻量字段抽取 -> 作为 evidence 注入 prompt -> LLM 综合判断
```

需要抽取的字段：

1. 合同编号。
2. 主体名称。
3. 金额。
4. 日期。
5. 税率。
6. 付款比例。
7. 工期。
8. 保修期。
9. 违约责任。
10. 争议解决方式。
11. 附件编号。
12. 表格标题。

规则层只负责提取，不直接下结论，避免正则误报。例如设备型号 `P101015A140G01L01` 不应被误判为合同编号。

## 十、缓存设计

缓存对象：

1. PDF 页面渲染图片。
2. OCR 结果。
3. LLM 判断结果。
4. VLM 判断结果。
5. 页面/条款块中间结果。

缓存 key：

```text
OCR: sha256(image_bytes + ocr_prompt_version)
LLM: sha256(left_text + right_text + business_prompt_version)
VLM: sha256(left_crop + right_crop + vlm_prompt_version)
```

第一版使用本地 JSON 缓存，后续可扩展 Redis 或数据库。

## 十一、输出设计

输出目录建议：

```text
runs/pdf_compare_demo/
  input/
  pages/
  crops/
  ocr/
  intermediate/
  output/
```

中间文件：

```text
page_inspection_left.json
page_inspection_right.json
left_blocks.json
right_blocks.json
left_clauses.json
right_clauses.json
matched_pairs.json
alignment_result.json
llm_results.json
vlm_results.json
```

最终输出：

```text
diff_results.json
diff_results.xlsx
visual_report/
annotated_report.docx 或 pdf_report.pdf
```

Excel 字段：

1. 序号。
2. 差异类型。
3. 严重程度。
4. 左侧页码。
5. 右侧页码。
6. 左侧原文。
7. 右侧原文。
8. 差异说明。
9. 风险提示。
10. 匹配置信度。
11. 差异置信度。
12. 是否需要人工复核。
13. diff_id。
14. pair_id。

## 十二、置信度设计

建议区分两个置信度：

```text
match_confidence：
这个块是否匹配到了正确对象。

diff_confidence：
模型对差异判断是否可信。
```

处理原则：

| 情况 | 处理 |
|---|---|
| match 高，diff 高 | 可作为正式差异 |
| match 高，diff 低 | 标记复核 |
| match 低，diff 高 | 可能比错对象，必须复核 |
| match 低，diff 低 | 不直接下结论，人工复核 |

## 十三、异常与降级策略

必须支持降级，不能因为某一页失败导致整个流程中断。

降级规则：

1. 文本提取失败 -> OCR。
2. OCR 失败 -> VLM 整页分析。
3. 局部裁剪失败 -> 整页 VLM。
4. LLM 失败 -> 输出保守结果，标记人工复核。
5. VLM 失败 -> 保留差异候选，标记人工复核。
6. 匹配低置信 -> 不强判一致。

## 十四、MVP 实施优先级

### P0：必须完成

1. PDF vs PDF 输入。
2. 页级文本/扫描识别。
3. 文本型 PDF 提取 text + bbox。
4. 扫描型 PDF OCR。
5. 统一 DocumentBlock。
6. 条款/段落块切分。
7. 块级匹配。
8. LLM 差异判断。
9. JSON 和 Excel 输出。
10. OCR/LLM 缓存。

### P1：增强能力

1. 页面漂移识别。
2. bbox 局部裁剪。
3. VLM 局部复核。
4. 表格块特殊处理。
5. 重复附件差异合并。
6. match_confidence / diff_confidence 分离。

### P2：生产优化

1. Redis 缓存。
2. 并发 OCR/VLM/LLM。
3. 可视化报告。
4. 人工复核界面。
5. 差异闭环标注。
6. 多业务策略 prompt 模板。

## 十五、代码结构建议

```text
pdf_compare/
  main.py
  config.yaml
  requirements.txt
  README.md

  inspectors/
    pdf_page_inspector.py

  parsers/
    pdf_text_parser.py
    pdf_renderer.py
    ocr_vlm.py

  processing/
    normalizer.py
    anchor_detector.py
    block_builder.py
    clause_splitter.py
    matcher.py
    alignment.py
    evidence_builder.py

  llm/
    qwen_client.py
    prompts.py
    semantic_judge.py

  vlm/
    cropper.py
    vlm_client.py
    visual_judge.py

  exporters/
    json_exporter.py
    excel_exporter.py
    report_exporter.py

  models/
    schemas.py

  utils/
    cache.py
    file_utils.py
    text_utils.py
    logger.py
```

## 十六、主流程伪代码

```python
def main():
    config = load_config()

    left_info = inspect_pdf_by_page(left_pdf)
    right_info = inspect_pdf_by_page(right_pdf)

    left_blocks = parse_pdf_to_blocks(left_pdf, left_info)
    right_blocks = parse_pdf_to_blocks(right_pdf, right_info)

    left_blocks = normalize_blocks(left_blocks)
    right_blocks = normalize_blocks(right_blocks)

    left_clauses = build_clause_blocks(left_blocks)
    right_clauses = build_clause_blocks(right_blocks)

    matched_pairs = match_clause_blocks(left_clauses, right_clauses)

    diff_candidates = build_diff_candidates(matched_pairs)

    evidence = build_field_evidence(diff_candidates)

    llm_results = judge_with_llm(diff_candidates, evidence, config)

    vlm_tasks = build_vlm_tasks_for_low_confidence(diff_candidates)
    vlm_results = judge_with_vlm(vlm_tasks, config)

    final_results = merge_results(
        diff_candidates,
        llm_results,
        vlm_results
    )

    export_json(final_results)
    export_excel(final_results)
    export_report(final_results)
```

## 十七、当前方案优势

相比纯页面 VLM：

1. 调用量更少。
2. 结果更可追溯。
3. 能定位到条款和区域。
4. 能处理页面漂移。
5. 能输出结构化 Excel。
6. 更适合后续做业务规则扩展。

相比纯 OCR 文本比对：

1. 能处理扫描件。
2. 能处理表格和图片区域。
3. 能通过 VLM 复核低置信内容。
4. 不完全依赖 OCR 准确率。

## 十八、当前限制

1. OCR 质量会影响扫描件对比效果。
2. PDF 文本提取可能遇到乱码字体。
3. 表格结构还原第一版不一定完整。
4. VLM 判断存在成本和耗时。
5. 页面漂移严重时仍需人工复核。
6. 不同业务场景下“新增内容是否算差异”需要通过 prompt 策略控制。
7. 置信度阈值需要用真实合同样本调参。

## 十九、结论

本方案的核心不是逐页比对，而是构建一个“内容块级合同 PDF 对比系统”。

最终架构可以概括为：

```text
页级识别
-> 结构化提取
-> 锚点/条款块对齐
-> 差异候选生成
-> LLM/VLM 复核
-> 置信度输出
```

这条路线兼顾了工程可解释性和大模型能力：常规文本差异由结构化流程处理，复杂扫描件、表格、低置信区域交给 VLM 判断。它比单纯全页 VLM 更节省成本，也比单纯规则或 OCR 文本比对更适合真实合同场景。

## 二十、技术细节补充

### 1. 块级对齐是系统精度上限

本方案的关键难点不在于单次 LLM/VLM 判断，而在于两份 PDF 的内容块是否正确对齐。如果对齐对象本身错误，后续模型判断即使很强，也可能是在错误上下文上判断。

第一版 P0 阶段建议采用简化匹配策略：

```text
条款编号匹配
+ 标题相似度
+ 正文文本相似度
+ 文档位置接近度
```

暂不在 P0 阶段一次性解决所有复杂边界，例如：

1. 弱编号误匹配。
2. 子条款归并。
3. 连续无编号子项吸收。
4. 附件标题和正文分离。
5. 表格跨页拆分。
6. 同一附件被 OCR 切成多个分页块。

这些问题可以在 P1 阶段结合真实样本逐步优化。已有 `contract_compare` 中的 `matcher.py` 已经处理过弱编号防错配、子条款归并、连续子项吸收等问题，新框架可以复用其思路，但需要适配 PDF 块边界不稳定、OCR 文本质量不一致的特点。

### 2. 页级文本质量检测需要细化

页级文件识别不能只判断“是否能抽出文字”，还要判断文字是否可靠。文本型 PDF 可能存在特殊字体编码，PyMuPDF 能提取出字符，但字符顺序、语义或编码可能异常。

建议增加以下质量指标：

```text
text_length：提取文字长度
cn_char_ratio：中文字符比例
digit_ratio：数字比例
punctuation_ratio：标点比例
garbled_char_ratio：乱码字符比例
line_order_score：行顺序合理性
keyword_hit_count：合同常见关键词命中数量
```

初步判断规则可以是：

```text
文字长度过短 -> weak / empty
乱码字符比例过高 -> garbled
中文、数字、标点比例严重异常 -> weak
连续行顺序明显错乱 -> weak
合同关键词几乎没有命中 -> weak
```

当页面文本质量为 `weak`、`garbled` 或 `empty` 时，不应直接进入文本对齐流程，而应降级到 OCR 或 VLM 路线。

### 3. 混合型 PDF 的统一处理

真实合同 PDF 可能是混合型：正文是电子文本 PDF，附件、盖章页或扫描材料是图片页。因此文件识别应以“页”为粒度，而不是只给整个 PDF 一个类型。

同一份 PDF 中可能出现：

```text
第 1-10 页：文本型页面
第 11 页：盖章扫描页
第 12-18 页：附件扫描页
```

处理原则是：

```text
文本型页面 -> PyMuPDF 提取 text + bbox
扫描型页面 -> 渲染图片 + OCR 提取 text + bbox
异常页面 -> 保留页面图像，等待 VLM 复核
```

无论解析路线不同，进入对齐层之前都必须统一成 `DocumentBlock` / `ClauseBlock`。也就是说，解析方式可以不同，但对齐层只面对统一数据结构。

如果两份 PDF 的同一业务位置一边是文本型、一边是扫描型，应按以下方式处理：

```text
PDF1 文本层 -> DocumentBlock
PDF2 OCR 层 -> DocumentBlock
两边统一进入 ClauseBlock 构建和 matcher 匹配
```

不应因为一边是文本型、一边是扫描型就直接走整页 VLM。只有在 OCR 低置信、文本乱码、块匹配低置信或表格/图片复杂时，才交给 VLM。

### 4. bbox 来源与坐标可信度

`bbox` 是差异定位和局部裁剪的基础，但不同来源的 bbox 精度不同。

建议在 `DocumentBlock` 中记录：

```python
bbox_source: str | None = None  # pymupdf / ocr / vlm / estimated
text_quality: str | None = None # good / weak / garbled / empty
```

不同来源的处理策略：

| bbox 来源 | 精度 | 使用建议 |
|---|---|---|
| pymupdf | 较高 | 可用于精确裁剪和定位 |
| ocr | 中等 | 可用于裁剪，但应加更大 padding |
| vlm | 较粗 | 适合区域级说明，不适合精确坐标 |
| estimated | 较低 | 只作为辅助定位，需人工复核 |

对于 OCR bbox 或 estimated bbox，最终结果应提高 `need_human_review` 的概率，避免把低精度定位包装成精确结论。

### 5. 局部裁剪需要上下文 padding

差异块反查到 bbox 后，不一定要把整页送给 VLM。可以只裁剪差异块附近区域，以减少输入长度并提升模型聚焦能力。

但裁剪区域不能只包含目标 bbox 本身，因为只截取一个数字、一行短句或半个表格单元时，模型缺少上下文，容易误判。

建议裁剪时增加 padding：

```text
文本块：上下扩展 1-2 行高度，左右扩展 30-60 px
表格块：扩展到完整行或完整列区域
OCR 块：比 PyMuPDF 块使用更大的 padding
最小裁剪高度：不低于 120 px
最大裁剪高度：不超过页面高度的 40%，超过则考虑整页或分块裁剪
```

局部裁剪失败或裁剪结果过小时，应降级为整页 VLM。

### 6. 动态位移容忍

页面漂移不应通过固定页码对齐处理。对于需要页面级兜底的场景，可采用动态 offset 的滑动窗口策略。

固定窗口的缺点是：一旦中间插入或删除内容，后续页面会持续错位。

建议使用动态偏移：

```python
current_offset = 0
for i, page1 in enumerate(pages1):
    center = i + current_offset
    best_j, score = find_best_match(
        page1,
        pages2,
        center=center,
        window=2,
    )
    if score >= threshold:
        current_offset = best_j - i
```

该策略适合处理小范围插页、删页、段落漂移导致的页码位移。对于文本型 PDF，更优先使用全文块序列对齐；动态滑动窗口主要作为扫描件或无法可靠文本化时的兜底。

### 7. 规则层改为证据层的实现方式

规则层不建议直接输出“合同编号不一致”“金额不一致”等最终结论，而应改为证据抽取层，避免正则误报。

例如：

```text
P101015A140G01L01
D-100
```

这类字符串可能是设备型号，不应仅凭“字母 + 数字”的形态判定为合同编号。

建议规则层输出：

```json
{
  "field": "contract_no_candidate",
  "value": "P101015A140G01L01",
  "context": "附件1采购明细表 型号列",
  "confidence": 0.3,
  "reason": "缺少合同编号上下文关键词"
}
```

然后由 LLM 结合上下文判断该字段是否真的属于合同编号或实质差异。

### 8. 置信度传递

每个阶段都应产生自己的置信度，并传递到最终结果中。

建议至少拆成两个核心置信度：

```text
match_confidence：块级对齐是否可信
diff_confidence：差异判断是否可信
```

置信度来源可以包括：

```text
文本相似度
条款编号匹配程度
标题匹配程度
OCR confidence
bbox_source
LLM 输出置信度
VLM 投票结果
是否触发降级路径
```

最终输出时，不应只给“有差异/无差异”，还应明确是否需要人工复核。

### 9. 与现有代码的复用关系

该 PDF 对比方案并不是从零开始，可以复用当前 `contract_compare` 中的大量模块。

| 新框架模块 | 可复用的现有代码 | 说明 |
|---|---|---|
| pdf_page_inspector.py | inspectors/file_inspector.py | 需要从文件级改为页级 |
| pdf_text_parser.py | parsers/pdf_parser.py | 需要保留 page + bbox |
| pdf_renderer.py | parsers/pdf_renderer.py | 可直接复用渲染逻辑 |
| ocr_vlm.py | parsers/ocr_qwen_vl.py | 可复用 OCR 调用和缓存逻辑 |
| normalizer.py | processing/normalizer.py | 可复用文本归一化逻辑 |
| clause_splitter.py | processing/clause_splitter.py | 需要适配 PDF 双侧输入 |
| matcher.py | processing/matcher.py | 需要泛化 docx/pdf 命名 |
| qwen_client.py | llm/qwen_client.py | 可复用 API 调用封装 |
| prompts.py | llm/prompts.py | 需要新增 PDF 对 PDF prompt |
| cache.py | utils/cache.py | 可复用本地缓存 |
| json_exporter.py | exporters/json_exporter.py | 可复用 JSON 输出 |
| excel_exporter.py | exporters/excel_exporter.py | 可复用 Excel 输出 |

新增模块主要包括：

```text
anchor_detector.py：识别强锚点和弱锚点
alignment.py：全文序列对齐、页面漂移分析
 evidence_builder.py：字段证据构造
cropper.py：bbox 局部裁剪
visual_judge.py：VLM 局部复核
```

其中 `matcher.py` 是复用价值最高但也最需要谨慎适配的模块。因为 PDF OCR 的块边界和 Word 段落边界不同，不能假设现有匹配逻辑在 PDF vs PDF 场景下完全等价。

### 10. alignment.py 与 matcher.py 的职责边界

`alignment.py` 和 `matcher.py` 都与“对齐”有关，但职责不同，不能混在一起。

```text
alignment.py：解决文档级位置关系问题
matcher.py：解决内容块之间的一对一/一对多匹配问题
```

更具体地说：

| 模块 | 职责 | 输入 | 输出 |
|---|---|---|---|
| alignment.py | 分析页面漂移、页码偏移、候选搜索范围 | 两份 PDF 的 page features、page text、page image similarity | page_alignment、page_offset、suspected_drift_ranges、candidate_page_windows |
| matcher.py | 在候选范围内匹配条款块/段落块 | left_clauses、right_clauses、alignment hints | matched_pairs、missing、extra、low_confidence_match |

推荐顺序是：

```text
1. 先做页级识别和内容提取
2. 生成 DocumentBlock / ClauseBlock
3. alignment.py 做粗粒度文档位置分析
4. matcher.py 在 alignment hints 约束下做块级匹配
5. 对 matcher 低置信结果，再回看 alignment 信息判断是否可能是页面漂移或跨页错位
```

也就是说，`alignment.py` 不直接判断“哪两个条款相同”，它只回答：

```text
PDF2 是否整体比 PDF1 偏移了几页？
中间是否出现疑似插页/删页？
某一段内容大概应该在右侧 PDF 的哪些页附近搜索？
是否存在连续 changed pages，疑似页面漂移？
```

`matcher.py` 才负责回答：

```text
左侧第十九条应该匹配右侧哪个条款块？
右侧附件6是新增，还是左侧附件6的跨页延续？
某个无编号段落是否应归并到前一个父条款？
某个表格分页是否应合并成一个业务差异？
```

二者的关系可以理解为：

```text
alignment.py 给 matcher.py 缩小搜索范围和提供位置先验；
matcher.py 产出最终块级匹配关系；
LLM/VLM 只消费 matcher.py 的匹配结果和低置信候选。
```

主流程中建议显式体现 alignment 的位置：

```python
left_clauses = build_clause_blocks(left_blocks)
right_clauses = build_clause_blocks(right_blocks)

alignment_result = analyze_alignment(
    left_pages=left_page_features,
    right_pages=right_page_features,
    left_clauses=left_clauses,
    right_clauses=right_clauses,
)

matched_pairs = match_clause_blocks(
    left_clauses,
    right_clauses,
    alignment_hints=alignment_result,
)

diff_candidates = build_diff_candidates(
    matched_pairs,
    alignment_result=alignment_result,
)
```

第一版可以简化：如果 `alignment.py` 尚未成熟，`matcher.py` 可以不依赖它，直接做全文块级匹配。但代码接口上应预留 `alignment_hints` 参数，方便后续接入页面漂移和动态 offset 能力。

### 11. MVP 落地建议

第一版不要追求一次性覆盖所有 PDF 异常场景。建议按以下方式落地：

```text
P0：只做文本型 PDF vs 文本型 PDF + 简化块级匹配 + LLM 判断 + Excel 输出
P1：加入扫描件 OCR + 混合型页级识别 + 缓存
P2：加入 bbox 裁剪 + VLM 局部复核 + 页面漂移分析
P3：优化附件、表格、跨页、重复分页差异合并
```

这样可以先验证核心链路是否成立，再逐步补齐复杂场景。系统精度的主要迭代方向应围绕块级对齐、OCR 质量和差异合并策略展开。

### 12. 三类置信度与归一化规则

前文已经提出 `match_confidence` 和 `diff_confidence`，但在真实 PDF 对比场景中，还需要补充 `extraction_confidence`。三类置信度应统一归一化到 0-1，分别描述不同阶段的可靠性，不能混为一个分数。

```text
extraction_confidence：内容提取是否可信
match_confidence：左右块匹配是否可信
diff_confidence：差异判断是否可信
```

三者含义如下：

| 置信度 | 含义 | 主要来源 |
|---|---|---|
| extraction_confidence | PDF 文本/OCR/bbox 提取质量是否可靠 | 文本质量、OCR confidence、bbox_source、乱码比例、页面类型 |
| match_confidence | 左右两个块是否匹配到了正确对象 | 条款号匹配、标题相似度、文本相似度、上下文锚点、位置先验 |
| diff_confidence | 差异判断是否可信 | LLM/VLM 输出、投票结果、规则证据一致性、是否存在冲突 |

建议统一分档：

```text
0.90 - 1.00：high，高可信
0.70 - 0.89：medium，中等可信
0.00 - 0.69：low，低可信
```

合同场景下可采用更保守的人工复核阈值：

```text
extraction_confidence < 0.75 -> 需要人工复核
match_confidence < 0.75 -> 需要人工复核
diff_confidence < 0.70 -> 需要人工复核
```

原因是前两层一旦出错，后续模型判断即使看起来很确定，也可能是在错误文本或错误匹配对象上做判断。

示例：

```json
{
  "diff_id": "diff_0012",
  "diff_type": "付款条件变化",
  "severity": "high",
  "summary": "右侧 PDF 将付款比例由 80% 调整为 70%。",
  "extraction_confidence": 0.93,
  "match_confidence": 0.88,
  "diff_confidence": 0.91,
  "confidence_level": "high",
  "need_human_review": false,
  "review_reasons": []
}
```

低置信示例：

```json
{
  "diff_id": "diff_0027",
  "diff_type": "疑似附件内容变化",
  "severity": "medium",
  "summary": "OCR 结果显示附件表格内容可能不一致，但扫描质量较低。",
  "extraction_confidence": 0.62,
  "match_confidence": 0.81,
  "diff_confidence": 0.74,
  "confidence_level": "low",
  "need_human_review": true,
  "review_reasons": [
    "OCR 提取置信度低",
    "bbox 来源为 estimated"
  ]
}
```

最终 `confidence_level` 不建议简单取平均值，而应采用保守策略：

```text
overall_confidence = min(
    extraction_confidence,
    match_confidence,
    diff_confidence
)
```

原因是整条链路的可信度受最薄弱环节限制。若任一环节低置信，最终结果都应提示人工复核。

也可以在报告中同时展示三类置信度，避免一个总分掩盖问题来源：

```text
提取可信度：0.93
匹配可信度：0.88
判断可信度：0.91
人工复核：否
```

这样业务人员可以知道问题到底出在 OCR、匹配，还是模型判断阶段。


三类阈值不应硬编码在代码中，应写入 `config.yaml`，方便不同业务场景调整。例如合同金额、付款条件等高风险场景可以使用更严格阈值，普通格式核验场景可以适当放宽。

配置示例：

```yaml
confidence:
  extraction_review_threshold: 0.75
  match_review_threshold: 0.75
  diff_review_threshold: 0.70
  high_threshold: 0.90
  medium_threshold: 0.70
  overall_strategy: "min"   # min / weighted
```

代码中只读取配置，不直接写死阈值：

```python
def need_review(result, config):
    thresholds = config["confidence"]
    reasons = []

    if result.extraction_confidence < thresholds["extraction_review_threshold"]:
        reasons.append("内容提取置信度低")
    if result.match_confidence < thresholds["match_review_threshold"]:
        reasons.append("块级匹配置信度低")
    if result.diff_confidence < thresholds["diff_review_threshold"]:
        reasons.append("差异判断置信度低")

    return bool(reasons), reasons
```

第一版建议默认使用上述经验阈值，后续用真实合同样本统计误报、漏报情况后再调参。

