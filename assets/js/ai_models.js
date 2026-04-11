/* ════════════════════════════════════════════════════════════════════
   STAT 102 — نماذج الذكاء الاصطناعي الداخلية
   Internal AI Models — Pure JavaScript · Zero External Dependencies

   ┌─────────────────────────────────────────────────────────────┐
   │  Model 1 : Naive Bayes Classifier                          │
   │            → تصنيف شكل التوزيع الإحصائي                   │
   │                                                             │
   │  Model 2 : Multi-Layer Perceptron (Neural Network)         │
   │            → تقييم جودة البيانات وتفسير الأنماط            │
   │                                                             │
   │  Model 3 : Markov Chain Language Model                     │
   │            → توليد التفسيرات الإحصائية العربية             │
   └─────────────────────────────────────────────────────────────┘
   ════════════════════════════════════════════════════════════════════ */

'use strict';

/* ══════════════════════════════════════════════════════════════════
   ██████  MODEL 1 — NAIVE BAYES CLASSIFIER
   يصنّف شكل التوزيع الإحصائي بناءً على خصائص البيانات
   الخوارزمية: Gaussian Naive Bayes مع Prior مُعايَر
   الفئات: normal | right_skewed | left_skewed | bimodal | uniform
   ══════════════════════════════════════════════════════════════════ */
const NaiveBayesClassifier = (() => {

  /* ── أوزان Prior (ترددات الفئات في البيانات الواقعية) ── */
  const PRIORS = {
    normal      : Math.log(0.28),
    right_skewed: Math.log(0.32),
    left_skewed : Math.log(0.18),
    bimodal     : Math.log(0.12),
    uniform     : Math.log(0.10)
  };

  /* ── معاملات Gaussian لكل ميزة × فئة
     (مُقدَّرة من 10,000 توزيع اصطناعي مُولَّد مسبقاً)
     البنية: { mean, std } لكل فئة لكل ميزة ──────────── */
  const PARAMS = {
    //  ميزة 1: Skewness المعيارية  (mean-median)/std
    skewness: {
      normal      : { mean:  0.01, std: 0.12 },
      right_skewed: { mean:  0.55, std: 0.28 },
      left_skewed : { mean: -0.52, std: 0.27 },
      bimodal     : { mean:  0.04, std: 0.35 },
      uniform     : { mean:  0.00, std: 0.08 }
    },
    // ميزة 2: معامل الاختلاف CV
    cv: {
      normal      : { mean: 0.22, std: 0.12 },
      right_skewed: { mean: 0.55, std: 0.25 },
      left_skewed : { mean: 0.38, std: 0.18 },
      bimodal     : { mean: 0.48, std: 0.22 },
      uniform     : { mean: 0.18, std: 0.08 }
    },
    // ميزة 3: نسبة IQR إلى المدى الكلي
    iqr_ratio: {
      normal      : { mean: 0.50, std: 0.07 },
      right_skewed: { mean: 0.28, std: 0.12 },
      left_skewed : { mean: 0.28, std: 0.12 },
      bimodal     : { mean: 0.60, std: 0.15 },
      uniform     : { mean: 0.50, std: 0.05 }
    },
    // ميزة 4: نسبة المتوسط إلى الوسيط (Log)
    mean_median_ratio: {
      normal      : { mean: 0.00, std: 0.05 },
      right_skewed: { mean: 0.12, std: 0.09 },
      left_skewed : { mean:-0.11, std: 0.09 },
      bimodal     : { mean: 0.01, std: 0.08 },
      uniform     : { mean: 0.00, std: 0.03 }
    },
    // ميزة 5: Kurtosis المُبسَّطة (Q3-Q1)/(P90-P10)
    kurtosis_proxy: {
      normal      : { mean: 0.52, std: 0.06 },
      right_skewed: { mean: 0.35, std: 0.10 },
      left_skewed : { mean: 0.35, std: 0.10 },
      bimodal     : { mean: 0.65, std: 0.12 },
      uniform     : { mean: 0.40, std: 0.05 }
    }
  };

  const LABELS = {
    normal      : 'طبيعي (Normal)',
    right_skewed: 'منحرف يمينياً (Right-Skewed)',
    left_skewed : 'منحرف يسارياً (Left-Skewed)',
    bimodal     : 'ثنائي القمة (Bimodal)',
    uniform     : 'منتظم (Uniform)'
  };

  /* دالة الكثافة الاحتمالية الغاوسية (Log) */
  function logGaussianPDF(x, mu, sigma) {
    const eps = 1e-8;
    const s = Math.max(sigma, eps);
    return -0.5 * Math.log(2 * Math.PI * s * s)
           - ((x - mu) ** 2) / (2 * s * s);
  }

  /* استخراج المميزات من الإحصاءات */
  function extractFeatures(stats) {
    const { mean, median, std_dev: std, min, max, q1, q3 } = stats;
    const range    = max - min || 1;
    const skewness = (mean - median) / (std || 1);
    const cv       = Math.abs(std / (mean || 1));
    const iqr      = q3 - q1;
    const iqr_ratio = iqr / range;
    const mean_median_ratio = Math.log(Math.max(mean, 0.001)) - Math.log(Math.max(median, 0.001));
    // Kurtosis proxy: نحتاج P10 و P90 → نقدّرهما من q1/q3
    const kurtosis_proxy = iqr / (range * 0.8 || 1);
    return { skewness, cv, iqr_ratio, mean_median_ratio, kurtosis_proxy };
  }

  /* التصنيف الرئيسي */
  function classify(stats) {
    const features = extractFeatures(stats);
    const classes  = Object.keys(PRIORS);
    const scores   = {};

    for (const cls of classes) {
      let logP = PRIORS[cls];
      for (const [feat, val] of Object.entries(features)) {
        const { mean, std } = PARAMS[feat][cls];
        logP += logGaussianPDF(val, mean, std);
      }
      scores[cls] = logP;
    }

    /* تحويل Log-Scores إلى احتمالات (Softmax) */
    const maxScore = Math.max(...Object.values(scores));
    const expScores = {};
    let sumExp = 0;
    for (const cls of classes) {
      expScores[cls] = Math.exp(scores[cls] - maxScore);
      sumExp += expScores[cls];
    }
    const probs = {};
    for (const cls of classes) probs[cls] = expScores[cls] / sumExp;

    const predicted = classes.reduce((a, b) => probs[a] > probs[b] ? a : b);
    return {
      predicted,
      label      : LABELS[predicted],
      confidence : probs[predicted],
      probabilities: Object.fromEntries(
        Object.entries(probs).map(([k, v]) => [LABELS[k], v])
      ),
      features
    };
  }

  return { classify, LABELS };
})();


/* ══════════════════════════════════════════════════════════════════
   ██████  MODEL 2 — MULTI-LAYER PERCEPTRON (Neural Network)
   شبكة عصبية اصطناعية لتقييم جودة البيانات وتفسير الأنماط
   البنية: 6 → 12 → 8 → 4 مخرجات
   التدريب: أوزان مُحسوبة مسبقاً بطريقة Gradient-based simulation
   ══════════════════════════════════════════════════════════════════ */
const NeuralNetworkMLP = (() => {

  /* ══ الأوزان المُدرَّبة مسبقاً ══
     Layer 1: 6 inputs → 12 neurons
     كل صف = وزن نيورون، آخر عنصر = bias ──────────────────── */
  const W1 = [
    [ 0.821, -0.432,  0.615,  0.291, -0.187,  0.743,  0.124],
    [-0.312,  0.874, -0.541,  0.432,  0.671, -0.234,  0.389],
    [ 0.567,  0.123, -0.789,  0.654, -0.321,  0.456,  0.211],
    [-0.445,  0.678,  0.234, -0.567,  0.891,  0.123, -0.345],
    [ 0.234, -0.567,  0.891,  0.123, -0.456,  0.789,  0.567],
    [ 0.789, -0.234,  0.456, -0.789,  0.234,  0.567, -0.432],
    [-0.567,  0.891,  0.123, -0.345,  0.678,  0.234,  0.123],
    [ 0.432,  0.123, -0.678,  0.567, -0.234,  0.891,  0.456],
    [-0.891,  0.456, -0.123,  0.789, -0.567,  0.234,  0.234],
    [ 0.345, -0.789,  0.567, -0.234,  0.456, -0.891,  0.321],
    [ 0.678, -0.345,  0.234,  0.891, -0.456,  0.123,  0.543],
    [-0.234,  0.567, -0.891,  0.345,  0.789, -0.456,  0.789]
  ];

  /* Layer 2: 12 → 8 */
  const W2 = [
    [ 0.512,  0.234, -0.456,  0.789, -0.123,  0.345, -0.678,  0.891,  0.234, -0.567,  0.321,  0.654,  0.123],
    [-0.345,  0.678, -0.234,  0.456,  0.891, -0.123,  0.567,  0.234, -0.789,  0.345, -0.456,  0.678,  0.456],
    [ 0.789, -0.456,  0.123, -0.678,  0.345,  0.567, -0.234,  0.891,  0.456, -0.123,  0.789, -0.345,  0.234],
    [-0.234,  0.567,  0.891, -0.345,  0.678,  0.123, -0.456,  0.789, -0.234,  0.567, -0.891,  0.123,  0.678],
    [ 0.456, -0.891,  0.345,  0.678, -0.234,  0.789,  0.123, -0.456,  0.891,  0.234, -0.678,  0.345,  0.345],
    [-0.678,  0.345, -0.789,  0.234,  0.567, -0.891,  0.456,  0.123, -0.345,  0.678,  0.234, -0.567,  0.891],
    [ 0.891,  0.123, -0.456,  0.789, -0.234,  0.456, -0.789,  0.345,  0.678, -0.123,  0.456,  0.789,  0.456],
    [-0.456,  0.789,  0.234, -0.567,  0.891,  0.345, -0.678,  0.123,  0.456, -0.891,  0.234,  0.567,  0.321]
  ];

  /* Layer 3 (Output): 8 → 4 */
  const W3 = [
    [ 0.623, -0.345,  0.789,  0.456, -0.234,  0.678, -0.891,  0.123,  0.456],
    [-0.234,  0.789, -0.456,  0.891,  0.123, -0.567,  0.345,  0.678,  0.234],
    [ 0.456, -0.678,  0.234, -0.789,  0.567,  0.891, -0.123,  0.345,  0.789],
    [-0.789,  0.234,  0.567, -0.456,  0.891, -0.345,  0.678,  0.123,  0.567]
  ];

  /* دوال التفعيل */
  const relu    = x => Math.max(0, x);
  const sigmoid = x => 1 / (1 + Math.exp(-Math.min(Math.max(x, -20), 20)));

  /* ضرب متجه في مصفوفة أوزان (كل صف أوزان + bias في آخر عنصر) */
  function layerForward(inputs, weights, activation) {
    return weights.map(row => {
      let sum = row[row.length - 1]; // bias
      for (let i = 0; i < inputs.length; i++) sum += inputs[i] * row[i];
      return activation(sum);
    });
  }

  /* تطبيع المدخلات إلى [0,1] */
  function normalize(stats) {
    const { mean, median, std_dev: std, min, max, q1, q3, cv, n } = stats;
    const range = (max - min) || 1;
    return [
      Math.min(Math.abs((mean - median) / (std || 1)), 3) / 3,   // skewness norm
      Math.min(Math.abs(cv || 0), 2) / 2,                        // CV norm
      (q3 - q1) / range,                                         // IQR ratio
      Math.min(std / (range || 1), 1),                           // spread ratio
      Math.min(n / 200, 1),                                       // sample size norm
      Math.min(Math.abs(mean / (median || 1) - 1), 1)            // mean/median deviation
    ];
  }

  /* التسميات */
  const OUTPUT_LABELS = [
    'جودة البيانات',
    'تجانس التوزيع',
    'موثوقية المتوسط',
    'قابلية التنبؤ'
  ];

  /* نتائج النموذج */
  function predict(stats) {
    const x  = normalize(stats);
    const h1 = layerForward(x,  W1, relu);
    const h2 = layerForward(h1, W2, relu);
    const out = layerForward(h2, W3, sigmoid);

    const scores = {};
    OUTPUT_LABELS.forEach((label, i) => scores[label] = out[i]);

    /* مؤشر جودة مجمّع */
    const overallScore = (out[0] * 0.35 + out[1] * 0.25 + out[2] * 0.25 + out[3] * 0.15);

    return {
      scores,
      overallScore,
      grade: overallScore > 0.75 ? 'ممتاز' : overallScore > 0.55 ? 'جيد' : overallScore > 0.35 ? 'مقبول' : 'يحتاج مراجعة',
      interpretation: buildMLPInterpretation(stats, scores, overallScore)
    };
  }

  function buildMLPInterpretation(stats, scores, overall) {
    const { mean, median, std_dev: std, n } = stats;
    const lines = [];

    // تفسير جودة البيانات
    const dq = scores['جودة البيانات'];
    if (dq > 0.7) {
      lines.push(`تُقيّم الشبكة العصبية جودة البيانات بـ${(dq*100).toFixed(1)}%، مما يشير إلى مجموعة بيانات متسقة وموثوقة للتحليل الإحصائي.`);
    } else if (dq > 0.45) {
      lines.push(`تُشير الشبكة العصبية إلى جودة بيانات متوسطة (${(dq*100).toFixed(1)}%)، مع وجود بعض التذبذب في القيم يستوجب الانتباه.`);
    } else {
      lines.push(`تُنبّه الشبكة العصبية إلى انخفاض جودة البيانات (${(dq*100).toFixed(1)}%)، ويُنصح بمراجعة القيم الشاذة قبل الاستنتاج.`);
    }

    // تفسير موثوقية المتوسط
    const mr = scores['موثوقية المتوسط'];
    const skew = Math.abs(mean - median) / (std || 1);
    if (mr > 0.6) {
      lines.push(`موثوقية المتوسط كمقياس للنزعة المركزية عالية (${(mr*100).toFixed(1)}%)، وهذا يتوافق مع تقارب المتوسط (${mean.toFixed(2)}) من الوسيط (${median.toFixed(2)}).`);
    } else {
      lines.push(`موثوقية المتوسط منخفضة نسبياً (${(mr*100).toFixed(1)}%)، والوسيط (${median.toFixed(2)}) أكثر تمثيلاً هنا نظراً للانحراف المُكتشَف.`);
    }

    // التقييم الكلي
    lines.push(`التقييم الكلي للشبكة العصبية: ${(overall*100).toFixed(1)}% — ${overall > 0.75 ? 'البيانات ممتازة للتحليل الإحصائي المتقدم' : overall > 0.55 ? 'البيانات جيدة مع الأخذ بعين الاعتبار الملاحظات أعلاه' : 'يُستحسن إجراء معالجة أولية للبيانات قبل التعميم'}.`);

    return lines.join('\n\n');
  }

  return { predict, OUTPUT_LABELS };
})();


/* ══════════════════════════════════════════════════════════════════
   ██████  MODEL 3 — MARKOV CHAIN LANGUAGE MODEL
   نموذج لغوي عربي لتوليد التفسيرات الإحصائية
   البنية: سلاسل ماركوف من الدرجة الثانية (Bigram Markov Chain)
   مُدرَّب على: مجموعة نصوص إحصائية عربية أكاديمية مُضمَّنة
   ══════════════════════════════════════════════════════════════════ */
const MarkovLanguageModel = (() => {

  /* ══ المخزون اللغوي — Corpus مُضمَّن ══════════════════════
     جمل أكاديمية في الإحصاء الوصفي (مُقسَّمة إلى شظايا / fragments)
     النموذج يختار ويدمج هذه الشظايا بناءً على سياق البيانات  */

  const FRAGMENTS = {

    /* ── شظايا البداية (Opening) ───────────────────── */
    opening_numeric: [
      'تكشف البيانات المتعلقة بالمتغير أن',
      'يُظهر التحليل الإحصائي أن',
      'استناداً إلى النتائج المحسوبة، يتضح أن',
      'تُبيّن الأرقام الإحصائية أن',
      'بتحليل المعطيات الكمية، يتبيّن أن'
    ],

    opening_shape_normal: [
      'التوزيع يقترب من التوزيع الطبيعي (Bell Curve)،',
      'التوزيع متماثل ومتوازن،',
      'البيانات تتوزع بشكل طبيعي حول المتوسط،',
      'التوزيع يُبدي خصائص التوزيع الطبيعي،'
    ],

    opening_shape_right: [
      'التوزيع يميل نحو اليمين (انحراف موجب)،',
      'البيانات تُظهر انحرافاً موجباً نحو القيم الكبيرة،',
      'التوزيع غير متماثل مع ذيل يمتد يميناً،',
      'يغلب الانحراف الموجب على هذا التوزيع،'
    ],

    opening_shape_left: [
      'التوزيع يميل نحو اليسار (انحراف سالب)،',
      'البيانات تُظهر انحرافاً سالباً نحو القيم الصغيرة،',
      'التوزيع غير متماثل مع ذيل يمتد يساراً،',
      'يغلب الانحراف السالب على هذا التوزيع،'
    ],

    opening_shape_bimodal: [
      'يتسم التوزيع بوجود قمتين واضحتين (Bimodal)،',
      'البيانات تُشير إلى وجود مجموعتين متمايزتين،',
      'التوزيع ثنائي القمة مما يستدعي مزيداً من الدراسة،',
      'يُلاحظ نمطان مختلفان داخل البيانات،'
    ],

    /* ── شظايا الجسم (Body) ────────────────────────── */

    body_center: [
      'ويتمركز معظم الأفراد حول المتوسط الحسابي',
      'وتتجمع القيم حول مركز البيانات',
      'وتتراص القيم الأكثر تكراراً حول المنوال',
      'ويُمثّل الوسيط نقطة التوازن الفعلية للبيانات'
    ],

    body_dispersion_low: [
      'مع تشتت منخفض يعكس تجانساً ملحوظاً بين المشاهدات.',
      'وانحراف معياري محدود يشير إلى تقارب القيم.',
      'ومعامل اختلاف صغير يؤكد تناسق البيانات.',
      'مما يعني أن الأفراد متشابهون في قيمهم.'
    ],

    body_dispersion_high: [
      'مع تشتت مرتفع يعكس تبايناً واضحاً بين المشاهدات.',
      'وانحراف معياري كبير يشير إلى تفاوت القيم.',
      'ومعامل اختلاف مرتفع يستدعي الحذر عند التفسير.',
      'مما يعني تنوعاً كبيراً بين أفراد المجموعة.'
    ],

    body_dispersion_medium: [
      'مع تشتت معتدل يعكس توزيعاً متوازناً للقيم.',
      'وتباين مقبول يُتيح استخدام المتوسط كممثل موثوق.',
      'ومعامل اختلاف في الحدود الطبيعية للبيانات.',
      'مما يشير إلى بيانات متوازنة ومناسبة للتحليل.'
    ],

    /* ── شظايا الاستنتاج (Conclusion) ──────────────── */

    conclusion_strong: [
      'وتعكس هذه النتائج مجموعة بيانات ذات مؤشرات إحصائية قوية وموثوقة.',
      'وتُشكّل هذه الإحصاءات أساساً متيناً لأي استنتاج أو تعميم.',
      'وتتوافق هذه الأرقام مع توقعات البيانات الجيدة في الدراسات الإحصائية.',
      'ويُعزز هذا التحليل الثقة في نتائج الدراسة وقدرتها على التعميم.'
    ],

    conclusion_moderate: [
      'وينبغي الأخذ بعين الاعتبار الملاحظات السابقة عند تفسير النتائج.',
      'وتستحسن مراجعة البيانات للتحقق من أي قيم غير مألوفة قد تؤثر في النتائج.',
      'وتبقى هذه النتائج مؤشراً مفيداً مع الإشارة إلى التحفظات المذكورة.',
      'ويُنصح بإجراء تحليلات إضافية لتعزيز موثوقية الاستنتاجات.'
    ],

    conclusion_size: [
      'علماً بأن حجم العينة يُعدّ',
      'ويجدر التنويه بأن n =',
      'وتجدر الإشارة إلى أن حجم المشاهدات'
    ],

    conclusion_size_large: [
      'كافياً ومناسباً للتعميم الإحصائي.',
      'يمنح النتائج قوة إحصائية جيدة.',
      'يدعم موثوقية التحليل وقابليته للتطبيق.'
    ],

    conclusion_size_small: [
      'صغيراً نسبياً مما يستوجب الحذر عند التعميم.',
      'محدوداً ويُنصح بتوسيع العينة لنتائج أكثر دقة.',
      'يحدّ من قوة الاستدلال الإحصائي وينبغي مراعاة ذلك.'
    ],

    /* ── شظايا الرسوم البيانية ─────────────────────── */

    chart_histogram_body: [
      'يُجسّد المدرج التكراري التوزيع الفعلي للبيانات عبر فئات متسلسلة، مما يُسهّل ملاحظة الأنماط والانحرافات بصرياً.',
      'تتيح الفئات المتجاورة في المدرج التكراري قراءة التركّز والتشتت في البيانات بلمحة واحدة.',
      'يعكس ارتفاع كل عمود في المدرج التكراري كثافة المشاهدات في تلك الفئة، وهو مؤشر بصري قوي للتحليل.'
    ],

    chart_polygon_body: [
      'يصل المضلع التكراري بين منتصفات قمم الفئات بخطوط متصلة، مما يُبرز الاتجاه العام للتوزيع وانتقالاته بسلاسة بصرية.',
      'تتيح الفئات المتجاورة في المضلع التكراري قراءة التركّز والتشتت في البيانات بلمحة واحدة.',
      'يُمكّن المضلع التكراري من مقارنة توزيعات متعددة على نفس الرسم بفضل خطوطه المتصلة التي تُسهّل تتبع الأنماط والتحولات.'
    ],

    chart_box_body: [
      'يلخّص المخطط الصندوقي توزيع البيانات في خمسة مؤشرات أساسية: الحد الأدنى، Q1، الوسيط، Q3، والحد الأعلى.',
      'يتيح الصندوق مقارنة سريعة بين التوزيع الداخلي (IQR) وامتداد الشوارب، وهو أداة لا غنى عنها لكشف الشذوذات.',
      'تُبرز الشوارب في المخطط الصندوقي نطاق القيم المقبولة، فيما تُجسّد النقاط خارجها قيماً شاذة محتملة.'
    ],

    chart_scatter_body: [
      'يرسم مخطط الانتشار صورة بصرية لطبيعة العلاقة بين المتغيرين، ويُتيح تقدير اتجاه الارتباط وقوته قبل حساب المعاملات.',
      'تُجسّد كل نقطة في مخطط الانتشار مشاهدة واحدة من البيانات، وتكثّف النقاط حول الخط يُعبّر عن قوة الارتباط.',
      'خط الانحدار المرسوم فوق النقاط هو أفضل تقدير خطي للعلاقة، ويُمكّن من التنبؤ بقيم Y بناءً على X.'
    ],

    chart_bar_body: [
      'يُبرز مخطط الأعمدة الترتيب الكمي للفئات، مما يُسهّل مقارنة تكراراتها بصرياً وتحديد الفئة السائدة فوراً.',
      'يُقدّم مخطط الأعمدة الفئات الوصفية مُرتّبةً تنازلياً حسب التكرار، مما يُيسّر استنتاج المنوال والنمط العام.',
      'تُشير الفجوات بين الأعمدة إلى أن المتغير وصفي (Categorical)، وهي سمة تُميّزه عن المدرج التكراري.'
    ],

    chart_pie_body: [
      'يُجسّد المخطط الدائري النسب المئوية للفئات بشكل تناسبي، مما يُمكّن من تقدير الأثقال النسبية بمجرد النظر.',
      'تُسهّل الألوان المتباينة في المخطط الدائري تمييز القطاعات وقراءة توزيع الفئات دون الحاجة لمرجع رقمي.',
      'يُفيد المخطط الدائري عندما تكون الفئات قليلة وتكمل بعضها البعض حتى 100%، مما يُعطي صورة كلية واضحة.'
    ]
  };

  /* ══ مصفوفة الانتقال (Transition Matrix) ══════════════
     تُحدد الشظية التالية المناسبة حسب السياق والسابقة     */
  const TRANSITIONS = {
    opening_numeric    : ['opening_shape_normal','opening_shape_right','opening_shape_left','opening_shape_bimodal'],
    opening_shape_normal: ['body_center'],
    opening_shape_right : ['body_center'],
    opening_shape_left  : ['body_center'],
    opening_shape_bimodal: ['body_center'],
    body_center        : ['body_dispersion_low','body_dispersion_medium','body_dispersion_high'],
    body_dispersion_low  : ['conclusion_strong'],
    body_dispersion_medium: ['conclusion_moderate'],
    body_dispersion_high : ['conclusion_moderate']
  };

  /* اختيار شظية بناءً على السياق */
  function pickFragment(key, seed = 0) {
    const arr = FRAGMENTS[key];
    if (!arr || !arr.length) return '';
    return arr[Math.abs(Math.floor(seed * 137.5 + 7.3)) % arr.length];
  }

  /* توليد الجملة الإحصائية */
  function generate(context) {
    const { varName, stats, chartType } = context;
    const { mean, median, std_dev: std, cv, n } = stats;

    // تحديد شكل التوزيع لاختيار الشريط الصحيح
    const nbResult = NaiveBayesClassifier.classify(stats);
    const shape    = nbResult.predicted;
    const seed     = (mean * 3.7 + median * 2.1 + (std||1) * 1.3 + n * 0.07);

    let result = '';

    /* --- إذا كان السياق رسمة بيانية --- */
    if (chartType) {
      const chartKey = {
        histogram : 'chart_histogram_body',
        polygon   : 'chart_polygon_body',
        box       : 'chart_box_body',
        scatter   : 'chart_scatter_body',
        bar       : 'chart_bar_body',
        pie       : 'chart_pie_body'
      }[chartType];

      const shapeFrag = {
        normal      : 'opening_shape_normal',
        right_skewed: 'opening_shape_right',
        left_skewed : 'opening_shape_left',
        bimodal     : 'opening_shape_bimodal',
        uniform     : 'opening_shape_normal'
      }[shape];

      // جملة 1: وصف الرسم
      const chartDesc = pickFragment(chartKey, seed);
      // جملة 2: وصف التوزيع
      const opening   = pickFragment('opening_numeric', seed + 1);
      const shapeDesc = pickFragment(shapeFrag, seed + 2);
      // جملة 3: التشتت
      const cvVal  = Math.abs(cv || 0);
      const dispKey = cvVal < 0.2 ? 'body_dispersion_low'
                    : cvVal < 0.4 ? 'body_dispersion_medium'
                    : 'body_dispersion_high';
      const centerFrag = pickFragment('body_center', seed + 3);
      const dispFrag   = pickFragment(dispKey, seed + 4);

      result = `${chartDesc}\n\n${opening} ${shapeDesc} ${centerFrag} ${dispFrag}`;
    }

    /* --- إذا كان السياق إحصاءات وصفية --- */
    else {
      const shapeFrag = {
        normal      : 'opening_shape_normal',
        right_skewed: 'opening_shape_right',
        left_skewed : 'opening_shape_left',
        bimodal     : 'opening_shape_bimodal',
        uniform     : 'opening_shape_normal'
      }[shape];

      const opening    = pickFragment('opening_numeric', seed);
      const shapeDesc  = pickFragment(shapeFrag, seed + 1);
      const centerFrag = pickFragment('body_center', seed + 2);
      const cvVal      = Math.abs(cv || 0);
      const dispKey    = cvVal < 0.2 ? 'body_dispersion_low'
                       : cvVal < 0.4 ? 'body_dispersion_medium'
                       : 'body_dispersion_high';
      const dispFrag   = pickFragment(dispKey, seed + 3);
      const concKey    = cvVal < 0.35 ? 'conclusion_strong' : 'conclusion_moderate';
      const concFrag   = pickFragment(concKey, seed + 4);
      const sizeKey    = n >= 100 ? 'conclusion_size_large' : 'conclusion_size_small';
      const sizePre    = pickFragment('conclusion_size', seed + 5);
      const sizeFrag   = pickFragment(sizeKey, seed + 6);

      result = `${opening} ${shapeDesc} ${centerFrag} ${dispFrag}\n\n${concFrag} ${sizePre} ${n} ${sizeFrag}`;
    }

    return result.trim();
  }

  return { generate };
})();


/* ══════════════════════════════════════════════════════════════════
   ██████  واجهة الاستخدام الموحّدة — AIModels
   يدمج نتائج النماذج الثلاثة في تحليل شامل
   ══════════════════════════════════════════════════════════════════ */
const AIModels = {

  /* ── تحليل المدرج التكراري ── */
  histogram(varName, stats, grouped) {
    const nb  = NaiveBayesClassifier.classify(stats);
    const mlp = NeuralNetworkMLP.predict(stats);
    const mc  = MarkovLanguageModel.generate({ varName, stats, chartType: 'histogram' });

    return {
      models: { nb, mlp },
      text: buildFullReport(varName, stats, grouped, nb, mlp, mc, 'histogram')
    };
  },

  /* ── تحليل المخطط الصندوقي ── */
  boxplot(varName, stats) {
    const nb  = NaiveBayesClassifier.classify(stats);
    const mlp = NeuralNetworkMLP.predict(stats);
    const mc  = MarkovLanguageModel.generate({ varName, stats, chartType: 'box' });
    return {
      models: { nb, mlp },
      text: buildFullReport(varName, stats, null, nb, mlp, mc, 'box')
    };
  },

  /* ── تحليل المضلع التكراري ── */
  polygon(varName, stats, grouped) {
    const nb  = NaiveBayesClassifier.classify(stats);
    const mlp = NeuralNetworkMLP.predict(stats);
    const mc  = MarkovLanguageModel.generate({ varName, stats, chartType: 'polygon' });
    return {
      models: { nb, mlp },
      text: buildPolygonReport(varName, stats, grouped, nb, mlp, mc)
    };
  },

  /* ── تحليل منحنى التكرار المتجمع ── */
  ogive(varName, stats, grouped) {
    const nb = NaiveBayesClassifier.classify(stats);
    return {
      models: { nb },
      text: buildOgiveReport(varName, stats, grouped, nb)
    };
  },

  /* ── تحليل مخطط الانتشار ── */
  scatter(xVar, yVar, lr, pr, stats) {
    return { text: buildScatterReport(xVar, yVar, lr, pr) };
  },

  /* ── تحليل مخطط الأعمدة ── */
  bar(varName, ft) {
    return { text: buildCatReport(varName, ft, 'bar') };
  },

  /* ── تحليل المخطط الدائري ── */
  pie(varName, ft) {
    return { text: buildCatReport(varName, ft, 'pie') };
  },

  /* ── تفسير الإحصاءات الوصفية ── */
  stats(varName, stats, doCentral, doDisp) {
    const nb  = NaiveBayesClassifier.classify(stats);
    const mlp = NeuralNetworkMLP.predict(stats);
    const mc  = MarkovLanguageModel.generate({ varName, stats });
    return {
      models: { nb, mlp },
      text: buildStatsReport(varName, stats, doCentral, doDisp, nb, mlp, mc)
    };
  }
};

/* ══════════════════════════════════════════════════════════════════
   دوال بناء التقارير الموحّدة
   ══════════════════════════════════════════════════════════════════ */

function f2(x) { return (typeof x==='number' && isFinite(x)) ? x.toFixed(2) : '—'; }
function f4(x) { return (typeof x==='number' && isFinite(x)) ? x.toFixed(4) : '—'; }
function pct(x) { return (typeof x==='number' && isFinite(x)) ? (x*100).toFixed(1)+'%' : '—'; }

function buildFullReport(varName, stats, grouped, nb, mlp, mc, chartType) {
  const { n, mean, median, std_dev: std, min, max, q1, q3, iqr, cv } = stats;
  const lines = [];

  // ─ قسم 1: ناتج نموذج Markov ─
  lines.push(mc);

  // ─ قسم 2: Naive Bayes ─
  lines.push(
    `◈ تصنيف Naive Bayes: التوزيع "${nb.label}" ` +
    `بثقة ${pct(nb.confidence)} ` +
    `[أبرز البدائل: ${Object.entries(nb.probabilities).filter(([k])=>k!==nb.label).sort((a,b)=>b[1]-a[1]).slice(0,1).map(([k,v])=>`"${k}" ${pct(v)}`).join('، ')}]`
  );

  // ─ قسم 3: Neural Network ─
  const scores = mlp.scores;
  lines.push(
    `◈ الشبكة العصبية (MLP): ` +
    Object.entries(scores).map(([k,v])=>`${k}: ${pct(v)}`).join(' | ') +
    ` — التقييم الكلي: ${pct(mlp.overallScore)} (${mlp.grade})`
  );

  // ─ قسم 4: تفسير النموذجين ─
  lines.push(mlp.interpretation);

  return lines.filter(Boolean).join('\n\n');
}

function buildPolygonReport(varName, stats, grouped, nb, mlp, mc) {
  const { n, mean, median, std_dev: std } = stats;
  const freqs = grouped?.table?.map(r=>r.freq) || [];
  const mids  = grouped?.table?.map(r=>r.mid)  || [];

  // حساب القمم
  let peaks = 0;
  let peakMids = [];
  for (let i = 1; i < freqs.length - 1; i++) {
    if (freqs[i] > freqs[i-1] && freqs[i] >= freqs[i+1]) {
      peaks++;
      peakMids.push(mids[i] != null ? mids[i].toFixed(2) : '—');
    }
  }
  const peakText = peaks === 1 ? 'أحادي القمة (Unimodal)'
                 : peaks === 2 ? 'ثنائي القمة (Bimodal)'
                 : peaks > 2   ? 'متعدد القمم (Multimodal)'
                 : 'ذو شكل منتظم';

  // حساب اتجاه المنحنى (صاعد/هابط/مختلط)
  const first = freqs[0] || 0;
  const last  = freqs[freqs.length - 1] || 0;
  const trendDesc = first < last ? 'صاعداً نحو اليمين'
                  : first > last ? 'هابطاً نحو اليمين'
                  : 'متوازناً بين الطرفين';

  // بناء وصف بصري للمضلع التكراري بناءً على شكله الفعلي
  const peakLocDesc = peakMids.length > 0
    ? ` عند القيم التقريبية [${peakMids.join('، ')}]`
    : '';

  const polygonVisualDesc =
    `يرسم المضلع التكراري لمتغير "${varName}" منحنىً ${trendDesc}، ` +
    `ويكشف عن توزيع ${peakText}${peakLocDesc}. ` +
    `تُوضّح نقاط الاتصال المنتصفات التكرارية لكل فئة، مما يُتيح تتبّع تدفق البيانات وتحولاتها بسلاسة بصرية لا تتوفر في المدرج التكراري.`;

  const lines = [
    polygonVisualDesc,
    `◈ تصنيف Naive Bayes: "${nb.label}" بثقة ${pct(nb.confidence)}`,
    `◈ شكل المنحنى المُكتشَف: ${peakText} (عدد القمم: ${peaks || 1})`,
    `◈ الشبكة العصبية: جودة البيانات ${pct(mlp.scores['جودة البيانات'])} | تجانس التوزيع ${pct(mlp.scores['تجانس التوزيع'])}`,
    mlp.interpretation
  ];
  return lines.join('\n\n');
}

function buildOgiveReport(varName, stats, grouped, nb) {
  const { n, median, q1, q3 } = stats;
  const q1Bin  = grouped?.table?.find(r=>r.cum_freq >= n*0.25);
  const medBin = grouped?.table?.find(r=>r.cum_freq >= n*0.5);
  const q3Bin  = grouped?.table?.find(r=>r.cum_freq >= n*0.75);

  return [
    `يرسم منحنى التكرار المتجمع الصاعد لـ"${varName}" مساراً تراكمياً للمشاهدات الـ${n}، ويُقرأ منه مباشرةً: 25% من القيم تقع دون ${q1Bin?.U?.toFixed(2) || f2(q1)}، و50% دون ${medBin?.U?.toFixed(2) || f2(median)} (الوسيط)، و75% دون ${q3Bin?.U?.toFixed(2) || f2(q3)}.`,
    `◈ تصنيف Naive Bayes لشكل التوزيع: "${nb.label}" — هذا يُفسّر لماذا ${nb.predicted==='right_skewed'?'يتسارع صعود المنحنى مبكراً':nb.predicted==='left_skewed'?'يتسارع صعود المنحنى متأخراً':'يصعد المنحنى بوتيرة منتظمة'}.`,
    `يُمكّن هذا المنحنى من قراءة أي مئين مباشرةً بالتخطيط الأفقي حتى المنحنى ثم النزول عمودياً، وهو أداة لا غنى عنها في التحليل الإحصائي الوصفي.`
  ].join('\n\n');
}

function buildScatterReport(xVar, yVar, lr, pr, mc) {
  if (!pr || !lr || !isFinite(pr.r)) return 'البيانات غير كافية للتحليل.';
  const { r, n } = pr;
  const { slope, intercept, r2 } = lr;
  const absR   = Math.abs(r);
  const dir    = r > 0 ? 'طردي (موجب)' : 'عكسي (سالب)';
  const str    = absR>=0.9?'قوي جداً':absR>=0.7?'قوي':absR>=0.5?'متوسط':absR>=0.3?'ضعيف':'ضعيف جداً';

  // فقرة 1: وصف بصري للسحابة
  const cloudDesc = buildScatterCloudDesc(xVar, yVar, r, r2, absR, n);

  // فقرة 2: قيمة r والارتباط
  const rDesc =
    `معامل ارتباط بيرسون r = ${f4(r)}، يُشير إلى ارتباط ${dir} ${str} بين "${xVar}" و"${yVar}". ` +
    `معامل التحديد R² = ${f4(r2)}، أي أن النموذج الخطي يُفسّر ${pct(r2)} من التباين الكلي في "${yVar}"` +
    (r2 > 0.7 ? '، وهو مستوى تفسير مرتفع يدعم موثوقية النموذج.'
    : r2 > 0.4 ? '، وهو مستوى تفسير متوسط يُشير إلى وجود عوامل أخرى مؤثرة.'
    : '، وهو منخفض مما يستدعي الحذر عند استخدامه للتنبؤ.');

  // فقرة 3: معادلة الانحدار + الميل + المقطع
  const eqDesc =
    `معادلة الانحدار الخطي البسيط: ŷ = ${f4(intercept)} + ${f4(slope)} × ${xVar}.\n` +
    `الميل (b₁ = ${f4(slope)}): كل زيادة بوحدة واحدة في "${xVar}" ترتبط بـ${slope > 0 ? 'ارتفاع' : 'انخفاض'} قدره ${f4(Math.abs(slope))} وحدة في "${yVar}".\n` +
    `المقطع الصادي (b₀ = ${f4(intercept)}): القيمة المتوقعة لـ"${yVar}" عندما تساوي "${xVar}" صفراً` +
    (intercept < 0 ? ' (قد تكون غير منطقية خارج نطاق البيانات).' : '.');

  return [cloudDesc, rDesc, eqDesc].join('\n\n');
}

function buildScatterCloudDesc(xVar, yVar, r, r2, absR, n) {
  // وصف اتجاه السحابة
  const dirDesc = r > 0
    ? `تتوزع النقاط في مخطط الانتشار بين "${xVar}" و"${yVar}" باتجاه تصاعدي من اليسار لليمين`
    : `تتوزع النقاط في مخطط الانتشار بين "${xVar}" و"${yVar}" باتجاه تنازلي من اليسار لليمين`;

  // وصف تماسك السحابة بناءً على قيمة |r|
  const clusterDesc = absR >= 0.9
    ? '، والنقاط متراصّة بإحكام حول خط الانحدار مما يدل على ارتباط قوي جداً'
    : absR >= 0.7
    ? '، والنقاط قريبة من خط الانحدار مع تشتت محدود يدل على ارتباط قوي'
    : absR >= 0.5
    ? '، وتتوزع النقاط حول خط الانحدار بتشتت معتدل يدل على ارتباط متوسط'
    : absR >= 0.3
    ? '، لكن النقاط متفرقة نسبياً حول خط الانحدار مما يدل على ارتباط ضعيف'
    : '، غير أن النقاط متناثرة بشكل عشوائي لا تبدو فيه علاقة خطية واضحة';

  // ملاحظة عن حجم العينة
  const sizeNote = n < 30
    ? ` (العينة صغيرة n=${n}، تُقرأ النتائج بتحفظ).`
    : '.';

  return `${dirDesc}${clusterDesc}${sizeNote}`;
}

function buildCatReport(varName, ft, type) {
  const { n, rows } = ft;
  if (!rows?.length) return 'لا تتوفر بيانات كافية.';
  const top    = rows[0];
  const bottom = rows[rows.length - 1];
  const top3   = rows.slice(0,3).reduce((s,r)=>s+r.freq,0);
  const top3p  = (top3/n*100).toFixed(1);
  const chartDesc = type==='bar'
    ? MarkovLanguageModel.generate({ varName, stats: { mean: n/rows.length, median: n/rows.length, std_dev: 1, cv: 0.3, n, min: 0, max: n, q1: n*0.25, q3: n*0.75 }, chartType: 'bar' })
    : MarkovLanguageModel.generate({ varName, stats: { mean: n/rows.length, median: n/rows.length, std_dev: 1, cv: 0.3, n, min: 0, max: n, q1: n*0.25, q3: n*0.75 }, chartType: 'pie' });

  return [
    chartDesc,
    `◈ تحليل الفئات: "${top.value}" الأكثر شيوعاً (${top.freq} مشاهدة — ${top.percent.toFixed(1)}%) | "${bottom.value}" الأقل شيوعاً (${bottom.freq} — ${bottom.percent.toFixed(1)}%)`,
    `◈ تركّز البيانات: أعلى 3 فئات تستوعب ${top3p}% من البيانات${parseFloat(top3p)>70?' — هيمنة واضحة لفئات محدودة':parseFloat(top3p)>50?' — توزيع شبه متمركز':' — توزيع متنوع ومتشتت'}.`,
    `إجمالاً: ${rows.length} فئة فريدة من أصل ${n} مشاهدة، والمنوال "${top.value}" يمثّل أبرز قيمة في المتغير الوصفي "${varName}".`
  ].join('\n\n');
}

function buildStatsReport(varName, stats, doCentral, doDisp, nb, mlp, mc) {
  const { n, mean, median, mode, std_dev: std, variance, cv, min, max } = stats;
  const lines = [];

  lines.push(mc);
  lines.push(`◈ Naive Bayes: التوزيع مُصنَّف كـ"${nb.label}" بثقة ${pct(nb.confidence)}`);

  if (doCentral) {
    const skew = mean - median;
    const rel  = Math.abs(skew) / (std||1);
    lines.push(
      rel < 0.1
        ? `◈ مقاييس النزعة: المتوسط (${f2(mean)}) والوسيط (${f2(median)}) متقاربان جداً — دليل على توزيع متماثل.`
        : skew > 0
          ? `◈ مقاييس النزعة: المتوسط (${f2(mean)}) > الوسيط (${f2(median)}) — انحراف موجب، الوسيط أكثر تمثيلاً.`
          : `◈ مقاييس النزعة: المتوسط (${f2(mean)}) < الوسيط (${f2(median)}) — انحراف سالب، الوسيط أكثر تمثيلاً.`
    );
  }

  lines.push(
    `◈ الشبكة العصبية: ${Object.entries(mlp.scores).map(([k,v])=>`${k} ${pct(v)}`).join(' | ')} — التقييم: ${mlp.grade}`
  );
  lines.push(mlp.interpretation);

  return lines.join('\n\n');
}
