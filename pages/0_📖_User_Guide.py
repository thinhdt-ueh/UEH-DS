from __future__ import annotations

import pandas as pd
import streamlit as st

from core.branding import page_header, render_footer
from core.data_io import SAMPLE_DATASETS
from core.i18n import get_lang, t

page_header("📖 User Guide", "📖 Hướng dẫn Sử dụng")

# ---------------------------------------------------------------------------
# Part 1 — How to use UEH-DS
# ---------------------------------------------------------------------------

st.markdown(t("## How to use UEH-DS", "## Cách sử dụng UEH-DS"))

st.markdown(
    t(
        """
UEH-DS is a no-code statistics, econometrics and machine-learning workbench.
You upload a dataset once, then run any of ~90 models across 19 categories
from the sidebar — every page reads from the same active dataset.
""",
        """
UEH-DS là một công cụ thống kê, kinh tế lượng và học máy không cần viết code.
Bạn tải dữ liệu lên một lần, sau đó chạy bất kỳ mô hình nào trong ~90 mô hình
thuộc 19 nhóm ở thanh bên trái — mọi trang đều dùng chung bộ dữ liệu đang hoạt động.
""",
    )
)

st.markdown(t("#### Step by step", "#### Các bước thực hiện"))
st.markdown(
    t(
        """
1. **Data** — upload a `.csv`/`.xlsx` file, or load one of the 11 bundled sample datasets (see table below). The active dataset is shown on every page.
2. **Pick a category** from the sidebar (e.g. Linear Models, Panel Data, ML Classification...).
3. **Pick a tab** inside that category for the specific model you want (e.g. OLS, Random Forest, K-Means...).
4. **Select variables** (dependent/independent, entity/time columns, features...) and adjust parameters/hyperparameters with the widgets provided.
5. **Click the Run/Train button.** Results appear below: key metrics, a coefficient/results table, interactive charts, and — for some models — a full text summary in an expander at the bottom.
6. **Download results** — every table has CSV/Excel download buttons, and every result has a **"Download full report (HTML)"** button that bundles metrics, tables and interactive charts into one self-contained file you can open in any browser or share.
7. **Switch language** any time with the English / Tiếng Việt toggle at the top-right of each page — your choice persists as you navigate.
""",
        """
1. **Data (Dữ liệu)** — tải lên file `.csv`/`.xlsx`, hoặc chọn 1 trong 11 bộ dữ liệu mẫu có sẵn (xem bảng bên dưới). Bộ dữ liệu đang dùng sẽ hiển thị ở mọi trang.
2. **Chọn một nhóm mô hình** ở thanh bên trái (vd: Mô hình Tuyến tính, Dữ liệu Bảng, Phân loại Học máy...).
3. **Chọn tab** trong nhóm đó ứng với mô hình cụ thể bạn muốn (vd: OLS, Random Forest, K-Means...).
4. **Chọn biến** (biến phụ thuộc/độc lập, cột thực thể/thời gian, đặc trưng...) và điều chỉnh tham số bằng các ô nhập liệu có sẵn.
5. **Bấm nút Chạy/Huấn luyện.** Kết quả hiện ngay bên dưới: các chỉ số chính, bảng hệ số/kết quả, biểu đồ tương tác, và với một số mô hình còn có bản tóm tắt đầy đủ dạng văn bản trong phần mở rộng ở cuối.
6. **Tải kết quả về** — mỗi bảng đều có nút tải CSV/Excel, và mỗi kết quả đều có nút **"Tải báo cáo đầy đủ (HTML)"** gộp chỉ số, bảng biểu và biểu đồ tương tác vào một file duy nhất, mở được bằng bất kỳ trình duyệt nào.
7. **Đổi ngôn ngữ** bất cứ lúc nào bằng nút English / Tiếng Việt ở góc trên-phải mỗi trang — lựa chọn của bạn được giữ nguyên khi chuyển trang.
""",
    )
)

st.markdown(t("#### Reading the results", "#### Đọc hiểu kết quả"))
st.markdown(
    t(
        """
- **Metrics row** (top): the most important numbers at a glance — R², accuracy, AIC, p-values, etc.
- **Coefficient / results table**: the detailed numeric output, sortable, downloadable.
- **Charts tabs**: diagnostic plots, forecasts, ROC curves, cluster projections, etc. — one tab per chart.
- **⚠️ Yellow warning boxes**: appear on models with no mature, widely-vetted Python package
  (Dynamic Panel GMM, Panel VAR, Panel Cointegration, ARFIMA, Tobit, Heckman, PSM, RDD,
  Synthetic Control, DQN). These are custom in-house implementations — cross-check against
  Stata/R before using them in a publication.
""",
        """
- **Hàng chỉ số** (trên cùng): những con số quan trọng nhất, xem nhanh — R², accuracy, AIC, p-value...
- **Bảng hệ số / kết quả**: kết quả số chi tiết, sắp xếp được, tải về được.
- **Các tab biểu đồ**: đồ thị chẩn đoán, dự báo, đường ROC, phép chiếu cụm... mỗi biểu đồ một tab.
- **Hộp cảnh báo màu vàng ⚠️**: xuất hiện ở các mô hình chưa có thư viện Python chuẩn, được kiểm
  chứng rộng rãi (Dynamic Panel GMM, Panel VAR, Panel Cointegration, ARFIMA, Tobit, Heckman, PSM,
  RDD, Synthetic Control, DQN). Đây là các cài đặt tự xây dựng — nên đối chiếu với Stata/R trước
  khi dùng cho công bố khoa học.
""",
    )
)

st.markdown(t("#### Sample datasets", "#### Bộ dữ liệu mẫu"))
st.caption(
    t(
        "11 bundled synthetic datasets, each purpose-built for certain model categories.",
        "11 bộ dữ liệu tổng hợp có sẵn, mỗi bộ được thiết kế riêng phù hợp với một số nhóm mô hình.",
    )
)
_dataset_hint = {
    "panel_esg_sample.csv": ("General panel-data models (FE/RE, Dynamic GMM, Mixed Effects...)", "Các mô hình dữ liệu bảng nói chung (FE/RE, Dynamic GMM, Mixed Effects...)"),
    "timeseries_returns_sample.csv": ("Univariate time series & volatility (ARIMA, GARCH, Regime Switching...)", "Chuỗi thời gian đơn biến & biến động (ARIMA, GARCH, Chuyển đổi Trạng thái...)"),
    "cross_section_sample.csv": ("Discrete choice & classification (Logit, Tobit, Heckman, ML Classification...)", "Biến rời rạc & phân loại (Logit, Tobit, Heckman, Phân loại Học máy...)"),
    "survival_sample.csv": ("Survival analysis (Kaplan-Meier, Cox PH, Parametric AFT)", "Phân tích sống sót (Kaplan-Meier, Cox PH, AFT tham số)"),
    "text_reviews_sample.csv": ("Topic modeling (LDA)", "Mô hình hóa chủ đề (LDA)"),
    "market_basket_sample.csv": ("Association rules (Apriori)", "Luật kết hợp (Apriori)"),
    "multi_asset_timeseries_sample.csv": ("Multi-series time series (VAR, VECM, Granger Causality, Prophet)", "Chuỗi thời gian đa biến (VAR, VECM, Nhân quả Granger, Prophet)"),
    "customer_segments_sample.csv": ("Clustering, dimensionality reduction, anomaly detection", "Phân cụm, giảm chiều dữ liệu, phát hiện bất thường"),
    "rdd_scholarship_sample.csv": ("Regression Discontinuity Design", "Hồi quy Gián đoạn (RDD)"),
    "school_students_sample.csv": ("Mixed Effects / multilevel models", "Mô hình Đa cấp (Mixed Effects)"),
    "marketing_sales_sample.csv": ("Linear Models / ML Regression (clean, strong signal)", "Mô hình Tuyến tính / Hồi quy Học máy (tín hiệu mạnh, rõ ràng)"),
}
idx_lang = 0 if get_lang() == "en" else 1
_rows = []
for label, filename in SAMPLE_DATASETS.items():
    hint = _dataset_hint.get(filename, ("", ""))
    _rows.append({t("Dataset", "Bộ dữ liệu"): label, t("Best for", "Phù hợp cho"): hint[idx_lang]})
st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Part 2 — Model catalog
# ---------------------------------------------------------------------------

st.markdown(t("## Model catalog", "## Danh mục mô hình"))
st.caption(
    t(
        "Every model in UEH-DS, grouped by category, with a one-line explanation of what it does and when to use it.",
        "Toàn bộ mô hình trong UEH-DS, theo từng nhóm, kèm giải thích ngắn gọn về công dụng và khi nào nên dùng.",
    )
)

CATALOG = [
    {
        "icon": "📈",
        "name": ("Linear Models", "Mô hình Tuyến tính"),
        "intro": (
            "Classical regression for a continuous outcome, and its variants for common violations of OLS assumptions.",
            "Hồi quy cổ điển cho biến kết quả liên tục, cùng các biến thể xử lý vi phạm giả định của OLS.",
        ),
        "models": [
            ("OLS (Ordinary Least Squares)", "The baseline linear regression — estimates the linear relationship between a dependent variable and one or more predictors by minimizing squared residuals.", "Hồi quy tuyến tính cơ bản — ước lượng quan hệ tuyến tính giữa biến phụ thuộc và các biến giải thích bằng cách tối thiểu hóa tổng bình phương phần dư."),
            ("GLS (Generalized Least Squares)", "OLS extended to handle autocorrelated or non-spherical error structures (e.g. AR(1) residuals), giving more efficient estimates than OLS when errors are correlated.", "Mở rộng của OLS để xử lý sai số tự tương quan hoặc không đồng nhất (vd: phần dư AR(1)), cho ước lượng hiệu quả hơn OLS khi sai số tương quan."),
            ("WLS (Weighted Least Squares)", "OLS with observation weights — used when error variance differs across observations (heteroskedasticity) and the variance pattern is known or estimable.", "OLS có trọng số cho từng quan sát — dùng khi phương sai sai số thay đổi giữa các quan sát (phương sai thay đổi) và biết hoặc ước lượng được quy luật thay đổi đó."),
            ("GLM (Generalized Linear Model)", "Extends linear regression to outcomes that aren't normally distributed (binary, count, etc.) via a link function and an error-distribution family (Gaussian, Binomial, Poisson, Gamma...).", "Mở rộng hồi quy tuyến tính cho các biến kết quả không phân phối chuẩn (nhị phân, đếm...) thông qua hàm liên kết và họ phân phối sai số (Gaussian, Binomial, Poisson, Gamma...)."),
            ("Quantile Regression", "Estimates the relationship at specific quantiles (e.g. median, 10th/90th percentile) of the outcome rather than just the mean — reveals effects that differ across the distribution.", "Ước lượng quan hệ tại các phân vị cụ thể (vd: trung vị, phân vị 10/90) của biến kết quả thay vì chỉ trung bình — cho thấy tác động khác nhau ở từng vị trí phân phối."),
        ],
    },
    {
        "icon": "🧮",
        "name": ("Panel Data", "Dữ liệu Bảng"),
        "intro": (
            "Models for data observed across both entities (firms, individuals...) and time — the core toolkit for corporate finance, ESG and policy panels.",
            "Các mô hình cho dữ liệu quan sát theo cả thực thể (công ty, cá nhân...) và thời gian — công cụ cốt lõi cho dữ liệu bảng tài chính doanh nghiệp, ESG và chính sách.",
        ),
        "models": [
            ("Fixed Effects (FE)", "Controls for all time-invariant, unobserved entity characteristics by estimating within-entity variation only — the standard choice when unobserved heterogeneity may correlate with regressors.", "Kiểm soát mọi đặc điểm thực thể không quan sát được và không đổi theo thời gian bằng cách chỉ ước lượng biến động trong nội bộ thực thể — lựa chọn chuẩn khi yếu tố không quan sát có thể tương quan với biến giải thích."),
            ("Random Effects (RE)", "Treats entity-level effects as random draws uncorrelated with regressors — more efficient than FE if that assumption holds (test with Hausman).", "Coi tác động theo thực thể là ngẫu nhiên, không tương quan với biến giải thích — hiệu quả hơn FE nếu giả định này đúng (kiểm định bằng Hausman)."),
            ("Hausman Test", "Formally tests FE vs. RE: rejects RE (favors FE) if entity effects appear correlated with the regressors.", "Kiểm định chính thức FE và RE: bác bỏ RE (chọn FE) nếu tác động thực thể có vẻ tương quan với biến giải thích."),
            ("Pooled OLS", "Ignores the panel structure and runs plain OLS on all entity-time observations — a baseline to compare against FE/RE.", "Bỏ qua cấu trúc dữ liệu bảng, chạy OLS thông thường trên toàn bộ quan sát thực thể-thời gian — làm mốc so sánh với FE/RE."),
            ("First-Difference (FD)", "Differences out entity fixed effects by working with period-to-period changes rather than levels — an alternative to FE, preferable with only 2 time periods or strong serial correlation.", "Loại bỏ tác động cố định thực thể bằng cách làm việc với mức thay đổi giữa các kỳ thay vì mức giá trị — thay thế cho FE, phù hợp hơn khi chỉ có 2 kỳ hoặc tự tương quan mạnh."),
            ("Dynamic Panel GMM (Arellano-Bond / Blundell-Bond)", "Handles a lagged dependent variable as a regressor (which biases FE/RE) using GMM instruments — the standard fix for dynamic panels with endogeneity.", "Xử lý biến phụ thuộc trễ làm biến giải thích (gây chệch cho FE/RE) bằng biến công cụ GMM — cách khắc phục chuẩn cho dữ liệu bảng động có nội sinh."),
            ("Panel VAR", "Vector autoregression estimated on panel data — captures dynamic interdependencies between multiple variables while accounting for entity effects.", "Mô hình tự hồi quy vectơ (VAR) ước lượng trên dữ liệu bảng — nắm bắt tương tác động giữa nhiều biến trong khi kiểm soát tác động thực thể."),
            ("Panel Cointegration (Pedroni / Kao)", "Tests whether a long-run equilibrium relationship exists between non-stationary panel series — the panel-data analogue of the Engle-Granger/Johansen tests.", "Kiểm định xem có tồn tại quan hệ cân bằng dài hạn giữa các chuỗi dữ liệu bảng không dừng hay không — tương tự kiểm định Engle-Granger/Johansen cho dữ liệu bảng."),
            ("Mixed Effects (Multilevel)", "For hierarchical/grouped data (students in schools, firms in industries) — adds a random intercept/slope per group instead of a single fixed effect per entity.", "Dành cho dữ liệu phân cấp/phân nhóm (học sinh trong trường, công ty trong ngành) — thêm hệ số chặn/hệ số góc ngẫu nhiên theo từng nhóm thay vì một tác động cố định cho mỗi thực thể."),
        ],
    },
    {
        "icon": "⏱️",
        "name": ("Time Series", "Chuỗi Thời gian"),
        "intro": (
            "Forecasting and dynamic-relationship models for a single series or several series observed over time.",
            "Các mô hình dự báo và quan hệ động cho một chuỗi hoặc nhiều chuỗi quan sát theo thời gian.",
        ),
        "models": [
            ("ARIMA", "AutoRegressive Integrated Moving Average — the workhorse univariate forecasting model, combining autocorrelation (AR), differencing for stationarity (I), and past-error correction (MA).", "Mô hình dự báo đơn biến kinh điển, kết hợp tự tương quan (AR), sai phân để đạt tính dừng (I), và điều chỉnh theo sai số quá khứ (MA)."),
            ("SARIMA", "ARIMA extended with a seasonal component — for series with repeating patterns at a fixed period (e.g. monthly, quarterly).", "ARIMA mở rộng thêm thành phần mùa vụ — cho chuỗi có mẫu hình lặp lại theo chu kỳ cố định (vd: theo tháng, theo quý)."),
            ("Exponential Smoothing (Holt-Winters)", "Forecasts as a weighted average of past observations with exponentially decaying weights; optionally models trend and seasonality — simple, robust, and a common ARIMA alternative.", "Dự báo bằng trung bình có trọng số của các quan sát quá khứ, trọng số giảm dần theo cấp số nhân; có thể mô hình hóa cả xu hướng và mùa vụ — đơn giản, ổn định, thường dùng thay thế ARIMA."),
            ("ARFIMA", "ARIMA with a fractional (non-integer) differencing order — for series with 'long memory', where autocorrelation decays slowly rather than exponentially.", "ARIMA với bậc sai phân phân số (không nguyên) — cho chuỗi có 'trí nhớ dài', tự tương quan suy giảm chậm thay vì theo hàm mũ."),
            ("VAR (Vector Autoregression)", "Models several time series jointly, each as a function of its own and every other series' past values — captures dynamic feedback between variables.", "Mô hình hóa đồng thời nhiều chuỗi thời gian, mỗi chuỗi là hàm của quá khứ chính nó và các chuỗi khác — nắm bắt phản hồi động giữa các biến."),
            ("VECM (Vector Error-Correction Model)", "VAR for cointegrated series — models both short-run dynamics and the pull back toward a shared long-run equilibrium.", "VAR dành cho các chuỗi đồng liên kết — mô hình hóa cả biến động ngắn hạn lẫn xu hướng quay về cân bằng dài hạn chung."),
            ("Granger Causality", "Tests whether the past of one series improves prediction of another beyond that series' own past — a statistical, not a true-causal, notion of 'causality'.", "Kiểm định xem quá khứ của một chuỗi có cải thiện dự đoán chuỗi khác ngoài quá khứ của chính nó hay không — là khái niệm 'nhân quả' theo nghĩa thống kê, không phải nhân quả thực sự."),
            ("Structural Time Series (Unobserved Components)", "State-space (Kalman filter) decomposition of a series into interpretable level, trend, seasonal and cycle components — an alternative to ARIMA with more transparent components.", "Phân rã chuỗi theo mô hình không gian trạng thái (bộ lọc Kalman) thành các thành phần dễ diễn giải: mức, xu hướng, mùa vụ, chu kỳ — thay thế ARIMA với các thành phần rõ ràng hơn."),
            ("Prophet", "Facebook/Meta's additive forecasting model (trend + seasonality + holidays) — popular for business time series with strong weekly/yearly patterns and works well with minimal tuning.", "Mô hình dự báo cộng tính của Facebook/Meta (xu hướng + mùa vụ + ngày lễ) — phổ biến cho chuỗi thời gian kinh doanh có mẫu hình tuần/năm rõ rệt, hoạt động tốt mà ít cần tinh chỉnh."),
            ("Deep Learning (RNN / LSTM / 1D-CNN)", "Neural-network forecasters trained on a sliding window of past values — LSTM/RNN capture sequential dependencies, 1D-CNN extracts local patterns; useful when relationships are too complex/non-linear for classical models.", "Bộ dự báo mạng nơ-ron huấn luyện trên cửa sổ trượt các giá trị quá khứ — LSTM/RNN nắm bắt phụ thuộc tuần tự, 1D-CNN trích xuất mẫu hình cục bộ; hữu ích khi quan hệ quá phức tạp/phi tuyến với mô hình cổ điển."),
        ],
    },
    {
        "icon": "📉",
        "name": ("Volatility / GARCH", "Biến động / GARCH"),
        "intro": (
            "Models for time-varying volatility (risk) — essential for asset returns, where large price moves cluster together.",
            "Các mô hình cho biến động (rủi ro) thay đổi theo thời gian — thiết yếu cho lợi suất tài sản, nơi các biến động giá lớn thường xuất hiện thành cụm.",
        ),
        "models": [
            ("ARCH", "Models volatility as a function of past squared shocks — the original conditional-heteroskedasticity model, capturing volatility clustering.", "Mô hình hóa biến động là hàm của các cú sốc bình phương trong quá khứ — mô hình phương sai có điều kiện gốc, nắm bắt hiện tượng biến động theo cụm."),
            ("GARCH", "Extends ARCH by also depending on past volatility itself (not just past shocks) — more parsimonious, the standard volatility model in finance.", "Mở rộng ARCH bằng cách phụ thuộc thêm vào chính biến động quá khứ (không chỉ cú sốc quá khứ) — gọn hơn, là mô hình biến động chuẩn trong tài chính."),
            ("EGARCH", "GARCH variant that allows volatility to respond asymmetrically to positive vs. negative shocks (the 'leverage effect' — bad news often raises volatility more than good news).", "Biến thể GARCH cho phép biến động phản ứng bất đối xứng với cú sốc dương và âm ('hiệu ứng đòn bẩy' — tin xấu thường làm tăng biến động nhiều hơn tin tốt)."),
            ("IGARCH", "GARCH with the persistence constrained to exactly 1 (shocks to volatility never fully decay) — models highly persistent, near-unit-root volatility.", "GARCH với độ bền vững ràng buộc đúng bằng 1 (cú sốc biến động không bao giờ suy giảm hoàn toàn) — mô hình hóa biến động rất bền vững, gần như nghiệm đơn vị."),
        ],
    },
    {
        "icon": "🔀",
        "name": ("Regime Switching", "Chuyển đổi Trạng thái"),
        "intro": (
            "Models where the data-generating process switches between a small number of hidden 'regimes' (e.g. bull/bear markets, expansion/recession).",
            "Các mô hình mà quá trình sinh dữ liệu chuyển đổi giữa một số ít 'trạng thái' ẩn (vd: thị trường tăng/giảm, mở rộng/suy thoái kinh tế).",
        ),
        "models": [
            ("Markov-Switching Regression", "The mean (and optionally variance) of a series switches between regimes according to a hidden Markov chain — estimates both the regime-specific parameters and the smoothed probability of being in each regime.", "Trung bình (và tùy chọn phương sai) của chuỗi chuyển đổi giữa các trạng thái theo chuỗi Markov ẩn — ước lượng cả tham số riêng từng trạng thái lẫn xác suất làm trơn thuộc từng trạng thái."),
            ("Markov-Switching Autoregression", "Same idea, but the autoregressive dynamics themselves (not just the mean) differ by regime — captures regime-dependent persistence, e.g. more volatile/mean-reverting in crises.", "Cùng ý tưởng, nhưng chính động lực tự hồi quy (không chỉ trung bình) khác nhau theo từng trạng thái — nắm bắt độ bền vững phụ thuộc trạng thái, vd: biến động/hồi quy về trung bình mạnh hơn trong khủng hoảng."),
        ],
    },
    {
        "icon": "🎯",
        "name": ("Discrete Choice", "Lựa chọn Rời rạc"),
        "intro": (
            "Models for outcomes that are categorical, ordinal, censored, or counts — where OLS is not appropriate.",
            "Các mô hình cho biến kết quả dạng phân loại, thứ bậc, bị cắt xén, hoặc đếm — nơi OLS không phù hợp.",
        ),
        "models": [
            ("Logit", "Binary-outcome model (0/1) via the logistic link — estimates the probability of the outcome and reports odds-ratio-style coefficients.", "Mô hình biến kết quả nhị phân (0/1) qua hàm liên kết logistic — ước lượng xác suất xảy ra và cho hệ số dạng tỷ số chênh (odds ratio)."),
            ("Probit", "Binary-outcome model via the normal-CDF link — similar to Logit in practice, preferred in some traditions (esp. when assuming latent-normal errors).", "Mô hình biến kết quả nhị phân qua hàm liên kết phân phối chuẩn tích lũy — tương tự Logit trong thực hành, được ưa chuộng ở một số trường phái (đặc biệt khi giả định sai số ẩn phân phối chuẩn)."),
            ("Multinomial Logit", "For an unordered categorical outcome with 3+ categories (e.g. choice of transport mode, industry sector) — models the probability of each category relative to a baseline.", "Dành cho biến kết quả phân loại không thứ tự có từ 3 nhóm trở lên (vd: lựa chọn phương tiện, ngành nghề) — mô hình hóa xác suất mỗi nhóm so với nhóm nền."),
            ("Ordered Logit / Probit", "For an ordinal outcome (e.g. Likert-scale agreement: 1-5) — respects the natural ordering of categories, unlike Multinomial Logit.", "Dành cho biến kết quả có thứ bậc (vd: thang đo Likert: 1-5) — tôn trọng thứ tự tự nhiên giữa các nhóm, khác với Logit Đa thức."),
            ("Poisson", "Count-outcome model (0, 1, 2, ...) — e.g. number of patents, number of visits — assumes the mean equals the variance.", "Mô hình biến kết quả dạng đếm (0, 1, 2, ...) — vd: số bằng sáng chế, số lần ghé thăm — giả định trung bình bằng phương sai."),
            ("Negative Binomial", "Count-outcome model like Poisson but allows the variance to exceed the mean ('overdispersion') — the more realistic default for most real count data.", "Mô hình biến kết quả dạng đếm giống Poisson nhưng cho phép phương sai lớn hơn trung bình ('phân tán quá mức') — lựa chọn mặc định thực tế hơn cho hầu hết dữ liệu đếm thực tế."),
            ("Tobit", "For a censored outcome (e.g. spending that's bunched at 0) — models the latent uncensored variable via maximum likelihood, correcting the bias plain OLS would have on censored data.", "Dành cho biến kết quả bị cắt xén (vd: chi tiêu dồn tại 0) — mô hình hóa biến tiềm ẩn không bị cắt xén bằng hợp lý cực đại, khắc phục độ chệch mà OLS thông thường sẽ gặp trên dữ liệu bị cắt xén."),
            ("Heckman Selection Model", "Corrects for sample-selection bias when the outcome is only observed for a non-random subsample (e.g. wages, observed only for people who choose to work) — two-step Probit + OLS with an inverse Mills ratio correction.", "Khắc phục độ chệch do chọn mẫu khi biến kết quả chỉ quan sát được trên một mẫu con không ngẫu nhiên (vd: tiền lương, chỉ quan sát được ở người đi làm) — hai bước Probit + OLS với hiệu chỉnh tỷ số nghịch đảo Mills."),
        ],
    },
    {
        "icon": "🧪",
        "name": ("Causal Inference", "Suy luận Nhân quả"),
        "intro": (
            "Methods designed specifically to estimate causal treatment effects (not just correlations) from observational or quasi-experimental data.",
            "Các phương pháp được thiết kế chuyên biệt để ước lượng tác động nhân quả (không chỉ tương quan) từ dữ liệu quan sát hoặc bán thực nghiệm.",
        ),
        "models": [
            ("IV / 2SLS (Instrumental Variables)", "Solves endogeneity (regressor correlated with the error term) using an instrument correlated with the regressor but not the outcome except through it — Two-Stage Least Squares is the standard estimator.", "Giải quyết nội sinh (biến giải thích tương quan với sai số) bằng một biến công cụ tương quan với biến giải thích nhưng không tương quan với biến kết quả ngoại trừ qua biến giải thích đó — 2SLS là ước lượng chuẩn."),
            ("Difference-in-Differences (DiD)", "Estimates a treatment effect by comparing the before/after change in a treated group against the before/after change in a control group — the workhorse of policy evaluation.", "Ước lượng tác động xử lý bằng cách so sánh mức thay đổi trước/sau của nhóm xử lý với mức thay đổi trước/sau của nhóm đối chứng — công cụ chủ lực trong đánh giá chính sách."),
            ("Propensity Score Matching (PSM)", "Matches treated units to similar untreated units based on their estimated probability of treatment (given observed covariates), then compares outcomes — approximates a randomized experiment from observational data.", "Ghép các đơn vị được xử lý với đơn vị không xử lý tương tự dựa trên xác suất được xử lý ước lượng (dựa trên các biến quan sát được), sau đó so sánh kết quả — mô phỏng thí nghiệm ngẫu nhiên từ dữ liệu quan sát."),
            ("Regression Discontinuity Design (RDD)", "Exploits a sharp, known cutoff rule (e.g. test score ≥ 80 gets a scholarship) — compares outcomes just above vs. just below the cutoff to estimate a local treatment effect.", "Tận dụng một ngưỡng cắt rõ ràng, đã biết (vd: điểm số ≥ 80 được học bổng) — so sánh kết quả ngay trên và ngay dưới ngưỡng để ước lượng tác động cục bộ."),
            ("Synthetic Control Method", "For a single treated unit (one country/firm/region) — builds a weighted combination of untreated 'donor' units that best reproduces its pre-treatment path, then treats the post-treatment gap as the effect.", "Dành cho một đơn vị xử lý duy nhất (một quốc gia/công ty/vùng) — xây dựng tổ hợp có trọng số từ các đơn vị đối chứng chưa xử lý sao cho khớp nhất với đường đi trước xử lý, sau đó coi khoảng cách sau xử lý là tác động."),
        ],
    },
    {
        "icon": "⏳",
        "name": ("Survival Analysis", "Phân tích Sống sót"),
        "intro": (
            "Models for time-to-event data (time to firm default, customer churn, death...) where some observations are censored (the event hasn't happened yet).",
            "Các mô hình cho dữ liệu thời gian đến sự kiện (thời gian đến khi công ty vỡ nợ, khách hàng rời bỏ, tử vong...) trong đó một số quan sát bị kiểm duyệt (sự kiện chưa xảy ra).",
        ),
        "models": [
            ("Kaplan-Meier", "Non-parametric estimate of the survival function (probability of 'surviving' past time t) — the standard first look at time-to-event data, with no distributional assumptions.", "Ước lượng phi tham số hàm sống sót (xác suất 'sống sót' qua thời điểm t) — cái nhìn đầu tiên chuẩn mực cho dữ liệu thời gian đến sự kiện, không cần giả định phân phối."),
            ("Cox Proportional Hazards", "Semi-parametric model relating covariates to the hazard (instantaneous risk) of the event, without assuming a baseline hazard shape — reports hazard ratios; the most widely used survival regression model.", "Mô hình bán tham số liên hệ các biến hiệp biến với hazard (rủi ro tức thời) của sự kiện, không cần giả định dạng hazard nền — báo cáo tỷ số rủi ro (hazard ratio); mô hình hồi quy sống sót được dùng rộng rãi nhất."),
            ("Weibull / Log-Normal / Log-Logistic AFT", "Parametric Accelerated Failure Time models — assume a specific baseline distribution for survival time and report time ratios (a covariate speeds up or slows down time-to-event), the opposite interpretation direction from Cox's hazard ratios.", "Mô hình Thời gian Thất bại Gia tốc (AFT) tham số — giả định một phân phối nền cụ thể cho thời gian sống sót, báo cáo tỷ số thời gian (biến hiệp biến làm tăng tốc hay chậm lại thời gian đến sự kiện), ngược hướng diễn giải so với tỷ số rủi ro của Cox."),
        ],
    },
    {
        "icon": "🧵",
        "name": ("Shrinkage / ML", "Co rút / Học máy"),
        "intro": (
            "Regularized linear regression — adds a penalty on coefficient size to reduce overfitting and, for Lasso, perform automatic variable selection.",
            "Hồi quy tuyến tính có chính quy hóa — thêm phạt lên độ lớn hệ số để giảm quá khớp, và với Lasso còn tự động chọn biến.",
        ),
        "models": [
            ("Lasso", "Adds an L1 penalty that shrinks some coefficients exactly to zero — performs automatic variable selection, useful with many candidate predictors.", "Thêm phạt L1 làm co một số hệ số về đúng bằng 0 — tự động chọn biến, hữu ích khi có nhiều biến giải thích tiềm năng."),
            ("Ridge", "Adds an L2 penalty that shrinks all coefficients toward zero (but rarely to exactly zero) — reduces variance/overfitting, especially useful with correlated predictors (multicollinearity).", "Thêm phạt L2 làm co tất cả hệ số về gần 0 (nhưng hiếm khi đúng bằng 0) — giảm phương sai/quá khớp, đặc biệt hữu ích khi các biến giải thích tương quan với nhau (đa cộng tuyến)."),
            ("Elastic Net", "Combines Lasso's L1 and Ridge's L2 penalties — gets variable selection like Lasso while handling correlated predictors better, like Ridge.", "Kết hợp phạt L1 của Lasso và L2 của Ridge — vừa chọn biến như Lasso vừa xử lý tốt các biến tương quan như Ridge."),
        ],
    },
    {
        "icon": "🎲",
        "name": ("Simulation / Bootstrap", "Mô phỏng / Bootstrap"),
        "intro": (
            "Resampling and simulation methods for studying estimator behavior and building confidence intervals without relying on analytic formulas.",
            "Các phương pháp mô phỏng và lấy mẫu lại để nghiên cứu hành vi của ước lượng và xây dựng khoảng tin cậy mà không cần công thức giải tích.",
        ),
        "models": [
            ("Monte Carlo Simulation", "Repeatedly simulates data from a known process to study an estimator's sampling distribution, bias, and confidence-interval coverage — a teaching/validation tool for understanding OLS behavior.", "Mô phỏng lặp lại dữ liệu từ một quá trình đã biết để nghiên cứu phân phối mẫu, độ chệch, và độ phủ khoảng tin cậy của ước lượng — công cụ giảng dạy/kiểm chứng để hiểu hành vi của OLS."),
            ("Bootstrap (Pairs / Residual / Block)", "Resamples the observed data itself (rather than simulating from a model) to estimate standard errors and confidence intervals — Pairs resamples rows, Residual resamples fitted residuals, Block preserves short-run dependence in time series.", "Lấy mẫu lại chính dữ liệu quan sát được (thay vì mô phỏng từ một mô hình) để ước lượng sai số chuẩn và khoảng tin cậy — Pairs lấy mẫu lại theo dòng, Residual lấy mẫu lại phần dư, Block giữ nguyên phụ thuộc ngắn hạn trong chuỗi thời gian."),
        ],
    },
    {
        "icon": "🤖",
        "name": ("ML Regression", "Hồi quy Học máy"),
        "intro": (
            "Machine-learning-style regression workflow (train/test split, evaluation metrics, feature importance) for a continuous outcome.",
            "Quy trình hồi quy theo phong cách học máy (chia tập huấn luyện/kiểm tra, chỉ số đánh giá, mức độ quan trọng của biến) cho biến kết quả liên tục.",
        ),
        "models": [
            ("Linear Regression", "Same model as OLS, but evaluated the ML way — trained on a training split, evaluated on a held-out test split with R²/MAE/RMSE.", "Cùng mô hình với OLS, nhưng đánh giá theo phong cách học máy — huấn luyện trên tập train, đánh giá trên tập test riêng với R²/MAE/RMSE."),
            ("Ridge / Lasso", "Same regularized regressions as in Shrinkage/ML, reused here in the train/test ML workflow.", "Cùng các mô hình hồi quy chính quy hóa như ở mục Co rút/Học máy, được tái sử dụng trong quy trình huấn luyện/kiểm tra ML."),
            ("Polynomial Regression", "Linear regression on polynomial-expanded features (x², x³, interactions...) — captures non-linear relationships while still being a linear model in the expanded feature space.", "Hồi quy tuyến tính trên các biến đã mở rộng đa thức (x², x³, tương tác...) — nắm bắt quan hệ phi tuyến trong khi vẫn là mô hình tuyến tính trong không gian biến đã mở rộng."),
            ("Gradient Boosting", "Builds an ensemble of shallow decision trees sequentially, each correcting the previous ones' errors — a strong general-purpose regressor, scikit-learn's built-in implementation.", "Xây dựng tập hợp các cây quyết định nông một cách tuần tự, mỗi cây sửa lỗi của các cây trước — bộ hồi quy đa dụng mạnh, cài đặt sẵn trong scikit-learn."),
            ("XGBoost / LightGBM / CatBoost", "Three industry-standard, highly optimized gradient-boosting libraries — typically faster and more accurate than plain Gradient Boosting, each with different internal tree-building strategies.", "Ba thư viện gradient boosting chuẩn công nghiệp, tối ưu hóa cao — thường nhanh và chính xác hơn Gradient Boosting thông thường, mỗi thư viện có chiến lược xây cây khác nhau."),
            ("Neural Network (MLP)", "A small feedforward neural network (multi-layer perceptron) — flexible non-linear function approximator; needs more data and tuning than tree-based models to shine.", "Mạng nơ-ron truyền thẳng nhỏ (perceptron đa lớp) — bộ xấp xỉ hàm phi tuyến linh hoạt; cần nhiều dữ liệu và tinh chỉnh hơn mô hình dựa trên cây để phát huy hiệu quả."),
            ("Ensemble (Voting / Stacking)", "Combines predictions from 2+ of the models above — Voting averages their predictions, Stacking trains a meta-model on top of them — usually more accurate and more robust than any single model.", "Kết hợp dự đoán từ 2 mô hình trở lên ở trên — Voting lấy trung bình dự đoán, Stacking huấn luyện một mô hình bậc trên dựa vào chúng — thường chính xác và ổn định hơn từng mô hình đơn lẻ."),
        ],
    },
    {
        "icon": "🌳",
        "name": ("ML Classification", "Phân loại Học máy"),
        "intro": (
            "Machine-learning workflow (train/test split, accuracy/precision/recall/F1/ROC-AUC, feature importance) for a categorical outcome.",
            "Quy trình học máy (chia tập huấn luyện/kiểm tra, accuracy/precision/recall/F1/ROC-AUC, mức độ quan trọng của biến) cho biến kết quả phân loại.",
        ),
        "models": [
            ("Logistic Regression", "Same idea as Logit, evaluated the ML way with a train/test split and classification metrics.", "Cùng ý tưởng với Logit, đánh giá theo phong cách học máy với tập train/test và các chỉ số phân loại."),
            ("Decision Tree", "Splits the data into branches based on a sequence of if/then rules on the features — easy to interpret, but prone to overfitting on its own.", "Chia dữ liệu thành các nhánh dựa trên chuỗi quy tắc nếu-thì trên các biến đặc trưng — dễ diễn giải, nhưng dễ quá khớp nếu dùng một mình."),
            ("Random Forest", "An ensemble (bag) of many decision trees, each trained on a random subset of data/features, with predictions averaged/voted — much more robust than a single tree.", "Tập hợp (bag) nhiều cây quyết định, mỗi cây huấn luyện trên tập con ngẫu nhiên của dữ liệu/biến, dự đoán được lấy trung bình/bỏ phiếu — ổn định hơn nhiều so với một cây đơn lẻ."),
            ("Gradient Boosting / XGBoost / LightGBM / CatBoost", "The classification counterparts of the boosting methods in ML Regression — usually the strongest out-of-the-box classifiers for tabular data.", "Phiên bản phân loại của các phương pháp boosting ở mục Hồi quy Học máy — thường là bộ phân loại mạnh nhất ngay khi dùng mặc định cho dữ liệu dạng bảng."),
            ("SVM (Support Vector Machine)", "Finds the hyperplane that separates classes with the widest possible margin — effective in high-dimensional spaces and with a clear margin of separation.", "Tìm siêu mặt phẳng phân tách các lớp với lề (margin) rộng nhất có thể — hiệu quả trong không gian nhiều chiều và khi có ranh giới phân tách rõ ràng."),
            ("KNN (K-Nearest Neighbors)", "Classifies a new point by the majority vote of its K closest points in the training data — simple, no training phase, but slower at prediction time and sensitive to feature scaling.", "Phân loại một điểm mới theo đa số phiếu bầu của K điểm gần nhất trong dữ liệu huấn luyện — đơn giản, không cần giai đoạn huấn luyện, nhưng dự đoán chậm hơn và nhạy với việc chuẩn hóa biến."),
            ("Naive Bayes", "Applies Bayes' theorem assuming features are independent given the class — fast, works surprisingly well for text/sentiment classification despite the unrealistic independence assumption.", "Áp dụng định lý Bayes với giả định các biến độc lập với nhau khi biết lớp — nhanh, hoạt động tốt bất ngờ cho phân loại văn bản/cảm xúc dù giả định độc lập không thực tế lắm."),
            ("Neural Network (MLP)", "Same feedforward network as in ML Regression, adapted for classification (predicting class probabilities).", "Cùng mạng nơ-ron truyền thẳng như ở mục Hồi quy Học máy, điều chỉnh cho phân loại (dự đoán xác suất từng lớp)."),
            ("Ensemble (Voting / Stacking)", "Combines 2+ classifiers above via majority/probability voting or a stacked meta-model — typically more accurate and stable than any single classifier.", "Kết hợp 2 bộ phân loại trở lên ở trên qua bỏ phiếu đa số/xác suất hoặc mô hình bậc trên — thường chính xác và ổn định hơn từng bộ phân loại đơn lẻ."),
        ],
    },
    {
        "icon": "🧩",
        "name": ("Clustering", "Phân cụm"),
        "intro": (
            "Unsupervised methods that group similar observations together without any labeled target.",
            "Các phương pháp không giám sát nhóm các quan sát tương tự lại với nhau mà không cần nhãn mục tiêu.",
        ),
        "models": [
            ("K-Means", "Partitions data into K clusters by iteratively assigning points to the nearest cluster center and updating centers — the most common, fast baseline clustering method; requires choosing K.", "Phân chia dữ liệu thành K cụm bằng cách lặp lại gán điểm vào tâm cụm gần nhất và cập nhật tâm — phương pháp phân cụm nền tảng, phổ biến, nhanh; cần chọn trước K."),
            ("Hierarchical Clustering", "Builds a tree (dendrogram) of nested clusters by successively merging (or splitting) the closest groups — doesn't require choosing K upfront, and the dendrogram shows cluster structure at every level.", "Xây dựng cây (dendrogram) các cụm lồng nhau bằng cách liên tục gộp (hoặc tách) các nhóm gần nhau nhất — không cần chọn trước K, dendrogram cho thấy cấu trúc cụm ở mọi mức độ."),
            ("DBSCAN", "Density-based clustering — groups points that are closely packed together and marks isolated points as noise/outliers; finds arbitrarily-shaped clusters and doesn't require choosing K.", "Phân cụm dựa trên mật độ — nhóm các điểm nằm gần nhau thành cụm và đánh dấu điểm cô lập là nhiễu/ngoại lai; tìm được cụm có hình dạng bất kỳ và không cần chọn trước K."),
            ("Gaussian Mixture Model (GMM)", "'Soft' probabilistic clustering — each point gets a probability of belonging to each cluster (rather than one hard assignment), assuming each cluster is a Gaussian distribution.", "Phân cụm xác suất 'mềm' — mỗi điểm có một xác suất thuộc về từng cụm (thay vì gán cứng một cụm duy nhất), giả định mỗi cụm là một phân phối Gaussian."),
        ],
    },
    {
        "icon": "🔻",
        "name": ("Dimensionality Reduction", "Giảm chiều Dữ liệu"),
        "intro": (
            "Projects many features down to 2-3 dimensions for visualization or as a preprocessing step, while preserving as much structure as possible.",
            "Chiếu nhiều biến đặc trưng xuống còn 2-3 chiều để trực quan hóa hoặc làm bước tiền xử lý, trong khi vẫn giữ lại càng nhiều cấu trúc dữ liệu càng tốt.",
        ),
        "models": [
            ("PCA (Principal Component Analysis)", "Finds the linear combinations of features that capture the most variance — fast, interpretable (loadings show which original features matter), and a common preprocessing step before other models.", "Tìm các tổ hợp tuyến tính của biến đặc trưng nắm giữ nhiều phương sai nhất — nhanh, dễ diễn giải (hệ số tải cho biết biến gốc nào quan trọng), thường dùng làm bước tiền xử lý trước các mô hình khác."),
            ("t-SNE", "Non-linear projection that preserves local neighborhood structure — excellent for visualizing cluster structure, but distances between well-separated clusters are not meaningful and results vary by run.", "Phép chiếu phi tuyến giữ cấu trúc lân cận cục bộ — rất tốt để trực quan hóa cấu trúc cụm, nhưng khoảng cách giữa các cụm tách biệt rõ không có ý nghĩa và kết quả thay đổi giữa các lần chạy."),
            ("UMAP", "Similar goal to t-SNE but generally faster and better at preserving global structure (relative distances between clusters are more meaningful) — a common modern alternative to t-SNE.", "Mục tiêu tương tự t-SNE nhưng thường nhanh hơn và giữ cấu trúc toàn cục tốt hơn (khoảng cách tương đối giữa các cụm có ý nghĩa hơn) — lựa chọn thay thế t-SNE phổ biến hiện nay."),
        ],
    },
    {
        "icon": "📚",
        "name": ("Topic Modeling", "Mô hình hóa Chủ đề"),
        "intro": (
            "Discovers latent themes running through a collection of text documents, without any labeled topics.",
            "Khám phá các chủ đề tiềm ẩn xuyên suốt một tập hợp văn bản, mà không cần nhãn chủ đề có sẵn.",
        ),
        "models": [
            ("LDA (Latent Dirichlet Allocation)", "Represents each document as a mixture of topics and each topic as a distribution over words — the standard topic-modeling algorithm; UEH-DS also reports UMass coherence and can search for the best number of topics automatically.", "Biểu diễn mỗi văn bản là một tổ hợp các chủ đề, mỗi chủ đề là một phân phối trên các từ — thuật toán mô hình hóa chủ đề chuẩn; UEH-DS còn báo cáo chỉ số UMass coherence và có thể tự động tìm số chủ đề tối ưu."),
        ],
    },
    {
        "icon": "🛒",
        "name": ("Association Rules", "Luật Kết hợp"),
        "intro": (
            "Finds 'if X then Y' patterns in transactional data — classic market-basket analysis.",
            "Tìm các mẫu hình 'nếu X thì Y' trong dữ liệu giao dịch — phân tích giỏ hàng kinh điển.",
        ),
        "models": [
            ("Apriori", "Mines frequent itemsets and derives rules like 'customers who buy diapers also buy beer', ranked by support, confidence and lift — the classic market-basket-analysis algorithm.", "Khai phá các tập mục thường xuyên và suy ra các luật kiểu 'khách mua tã cũng mua bia', xếp hạng theo support, confidence và lift — thuật toán phân tích giỏ hàng kinh điển."),
        ],
    },
    {
        "icon": "🕹️",
        "name": ("Reinforcement Learning", "Học Tăng cường"),
        "intro": (
            "An agent learns to make decisions through trial and error in an environment, guided by rewards — demonstrated here on a self-contained GridWorld/bandit simulation (no dataset needed).",
            "Một agent học cách ra quyết định thông qua thử-sai trong một môi trường, dẫn dắt bởi phần thưởng — minh họa qua mô phỏng GridWorld/bandit tự chứa (không cần dữ liệu).",
        ),
        "models": [
            ("Q-Learning", "Tabular, off-policy RL — learns the value of taking each action in each state (a Q-table) to maximize long-run reward, regardless of the exploration policy actually followed.", "RL dạng bảng, off-policy — học giá trị của mỗi hành động ở mỗi trạng thái (bảng Q) để tối đa hóa phần thưởng dài hạn, bất kể chính sách khám phá thực tế đang theo."),
            ("SARSA", "On-policy alternative to Q-Learning — learns the value of the policy it's actually following (including exploration), often yielding more cautious/safer learned behavior.", "Phương án thay thế Q-Learning theo kiểu on-policy — học giá trị của chính chính sách đang theo (kể cả phần khám phá), thường cho hành vi học được thận trọng/an toàn hơn."),
            ("DQN (Deep Q-Network)", "Q-Learning with a neural network approximating the Q-table — needed when the state space is too large for a table; UEH-DS uses a simplified custom version for teaching purposes.", "Q-Learning với mạng nơ-ron xấp xỉ bảng Q — cần thiết khi không gian trạng thái quá lớn để dùng bảng; UEH-DS dùng phiên bản đơn giản hóa tự xây dựng cho mục đích giảng dạy."),
            ("Multi-Armed Bandit", "The simplest RL setting — repeatedly choose among K options with unknown reward rates (e.g. trading strategies, ad variants, A/B test arms); compares Epsilon-Greedy, UCB and Thompson Sampling exploration strategies.", "Bối cảnh RL đơn giản nhất — lặp lại chọn giữa K lựa chọn có tỷ lệ thưởng chưa biết (vd: chiến lược giao dịch, phiên bản quảng cáo, nhánh A/B test); so sánh các chiến lược khám phá Epsilon-Greedy, UCB và Thompson Sampling."),
        ],
    },
    {
        "icon": "🚨",
        "name": ("Anomaly Detection", "Phát hiện Bất thường"),
        "intro": (
            "Unsupervised methods that flag the most unusual observations in the data — no labeled 'anomaly' examples needed.",
            "Các phương pháp không giám sát đánh dấu những quan sát bất thường nhất trong dữ liệu — không cần ví dụ 'bất thường' được gán nhãn sẵn.",
        ),
        "models": [
            ("Isolation Forest", "Isolates points by randomly splitting the feature space — anomalies, being 'few and different', get isolated in fewer splits than normal points, giving each point an anomaly score.", "Cô lập các điểm bằng cách chia ngẫu nhiên không gian đặc trưng — điểm bất thường, do 'hiếm và khác biệt', bị cô lập sau ít lần chia hơn điểm bình thường, từ đó tạo điểm số bất thường cho mỗi quan sát."),
            ("One-Class SVM", "Learns a boundary around the 'normal' data region — points falling outside the boundary are flagged as anomalies; effective when normal data forms a fairly compact region.", "Học một ranh giới bao quanh vùng dữ liệu 'bình thường' — các điểm nằm ngoài ranh giới bị đánh dấu là bất thường; hiệu quả khi dữ liệu bình thường tạo thành một vùng khá gọn."),
        ],
    },
    {
        "icon": "🔍",
        "name": ("Model Explainability", "Giải thích Mô hình"),
        "intro": (
            "Explains why a (typically 'black-box') model makes the predictions it does, beyond a single feature-importance number.",
            "Giải thích vì sao một mô hình (thường là 'hộp đen') đưa ra dự đoán như vậy, đi xa hơn một con số mức độ quan trọng biến đơn thuần.",
        ),
        "models": [
            ("SHAP (TreeExplainer)", "Game-theoretic method that attributes each prediction to individual feature contributions ('SHAP values') — shows both global feature importance and, per feature, whether high/low values push predictions up or down (beeswarm plot). Scoped here to tree-based models for fast, exact computation.", "Phương pháp dựa trên lý thuyết trò chơi, gán mỗi dự đoán cho đóng góp của từng biến riêng lẻ ('giá trị SHAP') — cho thấy cả mức độ quan trọng biến toàn cục lẫn, với từng biến, việc giá trị cao/thấp đẩy dự đoán lên hay xuống (biểu đồ beeswarm). Ở đây giới hạn cho mô hình dựa trên cây để tính toán nhanh, chính xác."),
        ],
    },
]

for cat in CATALOG:
    name = cat["name"][idx_lang]
    intro = cat["intro"][idx_lang]
    with st.expander(f"{cat['icon']} {name}"):
        st.caption(intro)
        rows = [{t("Model", "Mô hình"): m[0], t("Purpose / meaning", "Ý nghĩa / công dụng"): m[1 + idx_lang]} for m in cat["models"]]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

render_footer()
