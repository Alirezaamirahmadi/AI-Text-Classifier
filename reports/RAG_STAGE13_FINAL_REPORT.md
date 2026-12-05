# گزارش Stage 13 — بهینه‌سازی Generation و اعتبارسنجی RAG

**وضعیت فعلی: PARTIALLY_READY**  
**Commit بررسی‌شده:** `a47cefdbf9ffcc68957bfd79b4b3dc069b266b94`. GitHub Actions برای همین SHA موفق بوده است. اجرای نهایی D در فایل خروجی SHA زمان اجرا `afd7f8b71d334a7fc14b81c1434a529bfa3d25f7` را نشان می‌دهد و ثبت کرده که worktree هنگام اجرا تغییرات commit‌نشده داشته؛ این دو SHA را نباید یکی دانست.

## مقایسه با Stage 11

| اجرای تاریخی | نتایج ثبت‌شده | Performance | منبع/محدودیت |
|---|---|---|---|
| Stage 11 generation | برای ۴۰ پاسخ‌پذیر: ۴ answered، ۲۷ uncited، ۸ insufficient، ۱ invalid | در این اجرای generation ذخیره نشده | `outputs/rag_run_qwen3b.json` |
| Stage 11 performance | وضعیت کل این اجرای جدا: ۶ answered، ۲۸ uncited، ۴۲ insufficient، ۲ invalid | avg 3.056s، P95 5.676s | `outputs/rag_performance_final.json`؛ وضعیت‌ها با generation ادغام نشوند |

Stage 11 generation و performance اجراهای جدا هستند؛ شمارش وضعیت performance با شمارش generation ادغام نشده است. دیتاست در هر دو ۷۸ سؤال دارد.

## خط مبنای Stage 12

منبع: اجرای ذخیره‌شدهٔ `outputs/rag_stage12_e2e_results.json`، زمان `2026-11-27T17:51:30Z`؛ Qwen2.5-3B-Instruct، ایندکس `strategy_800_150`، top-k=5، context حداکثر 10,000 کاراکتر، ۷۸ سؤال.

- وضعیت‌ها: ۷ answered، ۳۴ uncited، ۳۶ insufficient_context، ۱ invalid_generation.
- Performance: میانگین 19.887s، P95=24.122s، توکن کل 115,152.
- خروجی روی commit Stage 11 ثبت شده و اجرای روی Stage 12 final SHA محسوب نمی‌شود.
- تفکیک از روی خود Dataset: از ۴۰ سؤال پاسخ‌پذیر، ۳۱ uncited، ۴ insufficient_context، ۱ invalid_generation و ۴ answered بودند. عدد ۳۴ uncited، شمار کل ۷۸ سؤال در اجرای Stage 12 است، نه فقط ۴۰ پاسخ‌پذیر.

## یافته‌های اولیه از ۳۴ مورد uncited

همهٔ ۳۴ سؤال، متن پاسخ خام و context ذخیره‌شده مرور شد. برای ۲۹ مورد، فایل مورد انتظار در top-5 وجود دارد ولی پاسخ خام citation ندارد؛ بنابراین علت محتمل قالب citation/پایبندی مدل به prompt است. برای ۵ مورد، فایل مورد انتظار در top-5 دیده نشد که نشانهٔ مشکل retrieval است. این تفکیک از روی تطبیق نام فایل انجام شده و causal proof نیست.

Prompt فعلی چندبار الزام citation و کوتاه بودن پاسخ را تکرار می‌کند، پاسخ را به ۱ تا ۳ جمله محدود می‌کند و یک مثال citation نامرتبط دارد. context تا ۱۰هزار کاراکتر است و Stage 12 نمونه‌هایی با چند chunk از یک سند دارد. این عوامل فرضیهٔ آزمایشی‌اند؛ هنوز با اجرای controlled تأیید نشده‌اند.

سه مورد false answer در گروه غیرقابل‌پاسخ: RAG-046 (ادعای ساختگی دربارهٔ گذرواژه)، RAG-047 (منطقهٔ استقرار از متن FastAPI Cloud نتیجه‌گیری شده)، RAG-071 (پاسخ FastAPI Cloud به سؤال Kubernetes/Helm). چهار false abstention: پاسخ‌پذیرهایی که final status آن‌ها insufficient_context شده‌اند؛ جزئیاتشان در `outputs/rag_stage13_failure_analysis.json` همراه Context ذخیره است.

## Prompt Comparison

سه نسخهٔ A/B/C به‌صورت آزمایشی افزوده شدند. اسکریپت `scripts/run_rag_stage13_prompt_comparison.py` ابتدا Retrieval را یک‌بار برای Dataset انجام می‌دهد و همان chunks/context را برای هر سه variant استفاده می‌کند؛ هر variant همهٔ ۷۸ سؤال را اجرا و نتایج را جدا ثبت می‌کند. هیچ promptی پیشاپیش برنده اعلام نشده است. بر اساس خروجی‌های A، نسخهٔ آزمایشی D با یک ادعا در هر bullet آماده و در اجرای مستقل ۷۸سؤالی آزمایش شد؛ فایل آن جداگانه ثبت شده و نتایج A/B/C را بازنویسی نمی‌کند.

نتیجهٔ واقعی اجرای محلی کاربر، ۷۸ مورد برای هر variant و بدون خطای provider:

| Variant | وضعیت کل ۷۸ | answered از ۴۰ پاسخ‌پذیر | uncited از ۴۰ پاسخ‌پذیر | Recall@5 | Avg / P95 (s) | توکن کل |
|---|---|---:|---:|---:|---:|---:|
| Stage 12 saved | ۷ answered، ۳۴ uncited، ۳۶ insufficient، ۱ invalid | ۴ | ۳۱ | not_measured در E2E file | 19.887 / 24.122 | 115,152 |
| A | ۴ answered، ۶ unverified_support، ۶۸ uncited | ۴ | ۳۳ | 0.95 | 24.924 / 35.253 | 109,747 |
| B | ۳ answered، ۴ invalid_generation، ۷۱ uncited | ۳ | ۳۴ | 0.95 | 19.423 / 27.314 | 105,070 |
| C | ۱ answered، ۱ invalid_generation، ۷۶ uncited | ۱ | ۳۸ | 0.95 | 26.032 / 39.963 | 109,403 |
| D (اجرای جداگانه) | ۲۷ answered، ۸ uncited، ۴۳ insufficient | ۲۵ | ۶ | 0.95 | 26.399 / 35.970 | 109,945 |

A/B/C نسبت به Stage 12 بهبودی در پاسخ‌های `answered` ندادند؛ A برابر ۴، B سه و C یک پاسخ از ۴۰ سؤال پاسخ‌پذیر داشتند. اجرای جداگانهٔ D در بخش بعد گزارش شده است. A/B/C برای هرکدام فقط یک اجرای performance دارند. این نتایج نشان می‌دهد این سه Prompt رد می‌شوند؛ prompt فعلی Stage 12 را فعلاً حفظ می‌کنیم و از انتخاب A/B/C به‌عنوان final خودداری می‌کنیم. داوری correctness/faithfulness/citation/relevancy برای خروجی‌های جدید هنوز `not_measured` است.

## بررسی متن خام و Citation در ۴۰ سؤال پاسخ‌پذیر

برای تفکیک خودداری از مشکل citation، روی `raw_generation` عبارت‌های صریح رایجِ نبود پاسخ با یک الگوی متنی case-insensitive شمارش شدند. این فقط شاخص تشخیصی است و ارزیابی معنایی کامل محسوب نمی‌شود. نتیجه: Stage 12=۴، A=۱، B=۲۶ و C=۸ پاسخ خام دارای چنین عبارتی داشتند. B به‌وضوح بیش‌ازحد خودداری می‌کند.

در A، ۳۸ پاسخ خام حداقل یک برچسب `[Source n]` داشتند و validator نیز در ۳۸ مورد citation را استخراج کرد؛ بااین‌حال ۳۳ مورد حداقل یک claim بدون citation داشتند و ۱۵ مورد شامل claim با پشتیبانی تأییدنشده بودند. این نشان می‌دهد مسئلهٔ A غالباً فقدان کامل برچسب منبع نیست؛ چندادعایی بودن پاسخ و پوشش citation برای تک‌تک ادعاها نقش دارد. در B فقط ۹ مورد برچسب خام داشتند (۶ مورد توسط validator استخراج شد) و در C این اعداد ۱۲ و ۱۲ بود؛ بنابراین دستور citation در B/C در عمل کمتر به خروجی قابل‌اعتبارسنجی تبدیل شده است. جزئیات شمارش در `outputs/rag_stage13_benchmark.json` آمده است.

### بررسی جزئی‌تر پاسخ‌های A که `uncited` شدند

از ۳۳ پاسخ `uncited` در ۴۰ سؤال پاسخ‌پذیر، ۳۱ پاسخ دست‌کم یک Citation قابل‌استخراج داشتند؛ در هر ۳۱ مورد شمارهٔ Citation در جایگاه منبعی از **Context نهایی** قرار داشت و هیچ شمارهٔ خارج از Context دیده نشد. بااین‌حال هر ۳۱ پاسخ حداقل یک Claim بدون Citation داشت و validator آن‌ها را به همین دلیل نپذیرفت. دو پاسخ دیگر هیچ Citation نداشتند. در ۱۲ پاسخ از این گروه، علاوه بر Claimهای بدون Citation، Claim پشتیبانی‌تأییدنشده نیز وجود داشت. در کل ۴۰ پاسخ‌پذیر نسخهٔ A، این نوع Claim در ۱۵ پاسخ دیده شد.

نمونهٔ RAG-001: جملهٔ «برای تعریف پارامتر مسیر از `{}` استفاده کنید» بدون Citation آمده و فقط جملهٔ بعدی `[Source 2]` دارد. این نمونه نشان می‌دهد رد شدن به‌خاطر پوشش ناقص Citation در سطح Claim است؛ نگاشت شمارهٔ Source به Context در این ۳۱ مورد خطا نشان نداده است. وجود شمارهٔ معتبر در Context به‌تنهایی اثبات نمی‌کند که منبع از نظر معنا ادعا را پشتیبانی می‌کند. جزئیات در `outputs/rag_stage13_benchmark.json` و `outputs/rag_stage13_failure_analysis.json` ثبت شد.

## اجرای نهایی Prompt D پس از اصلاح اعتبارسنجی bulletها

فایل اجرای کامل ۷۸سؤالی: `outputs/rag_stage13_prompt_D.json`. اجرا با Qwen2.5-3B-Instruct انجام شد؛ Recall@5=0.95، Provider errors=0، avg latency=5.979s، P95=9.981s و total tokens=111,665. فایل SHA سرشاخه `afd7f8b71d334a7fc14b81c1434a529bfa3d25f7` را ثبت می‌کند؛ فایل‌های Stage 13 در آن checkout ثبت‌نشده/تغییریافته بودند، بنابراین این اجرا clean-commit نیست.

| گروه | answered | insufficient_context | uncited | unverified_support |
|---|---:|---:|---:|---:|
| ۴۰ سؤال پاسخ‌پذیر | ۱۷ | ۱۲ | ۷ | ۴ |
| ۳۸ سؤال غیرقابل‌پاسخ | ۳ | ۳۳ | ۲ | ۰ |
| کل | ۲۰ | ۴۵ | ۹ | ۴ |

### ارزیابی معنایی ساختاریافته

فایل جزئیات: `outputs/rag_stage13_semantic_evaluation.json`. داوری با مدل مستقل GPT-6 انجام شد؛ داور از Qwen2.5-3B پاسخ‌دهنده جدا بود. نمرهٔ صحت فقط روی ۲۰ پاسخ دارای محتوا محاسبه شده: ۷ correct، ۹ partial و ۴ wrong؛ با نگاشت correct=1، partial=0.5 و wrong=0، امتیاز میانگین 0.575 است. از ۱۷ پاسخ به سؤال‌های پاسخ‌پذیر، ۷ correct، ۹ partial و ۱ wrong بودند.

- Faithfulness: ۱۸/۲۰=0.90 پاسخ محتوایی با Context سازگار بود.
- Citation Support معنایی: ۱۷/۲۰=0.85 پاسخ، ارجاع پشتیبان ادعاهایش داشت؛ هم‌پوشانی lexical به‌تنهایی معیار نبود.
- Answer Relevancy: میانگین 1.641 از ۲ برای هر ۷۸ سؤال.
- Abstention: در سؤال‌های پاسخ‌پذیر ۱۲/۴۰ به‌اشتباه `insufficient_context` شدند؛ ۷ مورد `uncited` و ۴ مورد `unverified_support` نیز پاسخ قابل‌ارائه ندادند. در غیرقابل‌پاسخ‌ها ۳۳/۳۸ صریحاً abstain شدند، ۲ مورد پاسخ را با Citation failure withheld کردند و ۳ مورد به‌اشتباه پاسخ دادند (RAG-041، RAG-045، RAG-047).

### اصلاح Citation Validation

بررسی D نشان داد `split_claims` قبلی bulletهای Markdown را گاهی یک Claim می‌گرفت و Citation انتهایی می‌توانست bulletهای بی‌Citation را پنهان کند. تابع اصلاح شد تا هر bullet جداگانه بررسی شود و تست regression برای Claim بی‌Citation در bullet دوم اضافه شد. اجرای تازهٔ D بالا با parser اصلاح‌شده انجام شده است. تست چهارسویه و full suite که کاربر قبلاً گزارش کرده بود (۴ و ۱۷۵ passed) قبل از این اصلاح بودند؛ نتیجهٔ pytest پس از اصلاح هنوز ارائه نشده است.

نتیجهٔ کیفیت: D نسبت به Stage 12 وضعیت `answered` پاسخ‌پذیر را از ۴ به ۱۷ بالا برد، اما تنها ۷ پاسخ از ۱۷ پاسخ محتوایی دقیقاً correct بودند؛ ۱۲ false abstention و ۳ false answer باقی است. بنابراین بهبود تعداد پاسخ‌ها به‌تنهایی برای پذیرش کافی نیست.

## Retrieval و Context

- Retrieval فعلی dense/FAISS است. Hybrid retrieval یا reranker اضافه نشده؛ بدون benchmark وارد معماری نشود.
- حذف duplicate فعلی exact-text است؛ تکرار chunkهای متفاوت از یک سند باقی می‌ماند.
- ترتیب همان رتبهٔ retrieval است؛ context با سقف 10,000 کاراکتر ساخته می‌شود.
- در Stage 12، برای ۲۹ مورد از ۳۴ پاسخ uncited، expected source در top-5 حاضر بود. در هر سه اجرای A/B/C، Recall@5 روی ۴۰ سؤال پاسخ‌پذیر برابر 0.95 شد؛ پس retrieval مشترک بین variantها تفاوت نداشت.

## Performance

سه اجرای مستقل dedicated D پیش از اصلاح bullet parser ثبت شده‌اند: میانگین run-level average=4.350s، میانگین run-level P95=12.339s، میانگین توکن=110,224 و مجموع Provider errors=0. آن‌ها در `outputs/rag_stage13_performance.json` جدا ذخیره‌اند. اجرای کامل E2E D پس از اصلاح parser avg=5.979s و P95=9.981s داشت. این اجرای تازه با سه تکرار قبلی ادغام نشده است؛ settings/endpoint در اجرای تاریخی Stage 12 کامل ثبت نشده، پس مقایسهٔ latency مراحل قطعی نیست. Stage 11 baseline تاریخی avg=3.056s/P95=5.676s هم از اجرای جداست. Latency breakdown retrieval/provider/inference همچنان `not_measured` است.

## Benchmark و Regression

Benchmark و نتایج معنایی در `outputs/rag_stage13_benchmark.json` و `outputs/rag_stage13_semantic_evaluation.json` ثبت شده‌اند. سه اجرای Performance اختصاصی قبلی D به‌صورت جداگانه در `outputs/rag_stage13_performance.json` حفظ شده‌اند؛ E2E جدید بعد از parser fix (avg=5.979s، P95=9.981s) به‌عنوان پروتکل جدا ثبت شده است. GitHub Actions برای commit `a47cefdbf9ffcc68957bfd79b4b3dc069b266b94` با موفقیت پایان یافت (run `47578790431`). مراحل نصب dependencyها، تست‌های RAG و citation smoke test همگی موفق بودند. شمار دقیق تست‌ها از خروجی خلاصه‌شده ثبت نشده است؛ نتیجه را فقط به‌صورت CI سبز گزارش می‌کنیم.

## گام‌های باقی‌مانده

1. در صورت نیاز به ثبت گزارش به‌روز در GitHub، همین گزارش و `outputs/rag_stage13_regression.json` را commit و push کنید.
2. اجرای محلی کامل pytest پس از اصلاح bullet parser، با SHA خودش، هنوز ثبت نشده است.


## وضعیت پذیرش

**PARTIALLY_READY** — اجرای D و ارزیابی معنایی مستقل انجام شده، اما صحت و Citation هنوز خطا دارند: ۴ پاسخ محتوایی wrong، سه پاسخ به سؤال غیرقابل‌پاسخ، و ۱۲ false abstention. CI روی SHA بالا سبز است. شمار محلی ۱۷۵ تستی که قبلاً گزارش شده بود پیش از اصلاح parser بوده و اجرای محلی پس از اصلاح parser هنوز مستند نشده است.


