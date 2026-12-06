from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Streamlit page setup
st.set_page_config(page_title="咖啡門市營收與庫存分析", layout="wide")

DATA_DIR = Path(__file__).parent / "data"

CATEGORY_ZH = {
    "Beverages": "飲料",
    "Food": "食品",
    "Whole Bean/Teas": "咖啡豆／茶",
    "Merchandise": "周邊商品",
    "Add-ons": "加料",
}
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAY_ZH = {
    "Monday": "週一", "Tuesday": "週二", "Wednesday": "週三",
    "Thursday": "週四", "Friday": "週五", "Saturday": "週六", "Sunday": "週日",
}

# Windows 常見中文字型；沒有字型時仍可顯示英文商品名稱與圖表
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


@st.cache_data
def load_data():
    sales_columns = [
        "transaction_id", "transaction_date", "sales_outlet_id", "product_id",
        "quantity", "line_item_amount", "promo_item_yn",
    ]
    sales = pd.read_csv(
        DATA_DIR / "sales receipts.csv",
        usecols=lambda column: column in sales_columns,
    )
    products = pd.read_csv(
        DATA_DIR / "product.csv",
        usecols=["product_id", "product_group", "product"],
    )

    # 整理欄位型態，避免日期或金額被當成一般文字
    sales["transaction_date"] = pd.to_datetime(sales["transaction_date"], errors="coerce")
    for column in ["sales_outlet_id", "product_id", "quantity", "line_item_amount"]:
        sales[column] = pd.to_numeric(sales[column], errors="coerce")
    products["product_id"] = pd.to_numeric(products["product_id"], errors="coerce")

    # 商品編號是兩張表的共同欄位；many_to_one 檢查商品表沒有重複編號
    merged = pd.merge(
        sales,
        products,
        how="left",
        on="product_id",
        validate="many_to_one",
    )
    merged["product_group"] = merged["product_group"].astype("category")
    # 先轉成 object，讓 map 後的中文類別可安全補上未翻譯或缺值項目
    raw_group = merged["product_group"].astype("object")
    merged["商品類別"] = raw_group.map(CATEGORY_ZH).fillna(raw_group).astype("category")

    outlets = pd.read_csv(DATA_DIR / "sales_outlet.csv")
    outlets["sales_outlet_id"] = pd.to_numeric(outlets["sales_outlet_id"], errors="coerce")
    neighborhood_column = "Neighorhood" if "Neighorhood" in outlets.columns else "Neighborhood"
    if neighborhood_column not in outlets.columns:
        outlets[neighborhood_column] = ""
    outlets = outlets[["sales_outlet_id", neighborhood_column]].rename(
        columns={neighborhood_column: "商圈"}
    )

    inventory_path = DATA_DIR / "pastry inventory.csv"
    inventory = pd.read_csv(inventory_path)
    inventory["transaction_date"] = pd.to_datetime(inventory["transaction_date"], errors="coerce")
    for column in ["sales_outlet_id", "product_id", "start_of_day", "quantity_sold", "waste"]:
        inventory[column] = pd.to_numeric(inventory[column], errors="coerce")
    inventory = inventory.merge(
        products[["product_id", "product"]],
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    inventory["耗損率"] = inventory["waste"] / inventory["start_of_day"].replace(0, pd.NA)
    return merged, outlets, inventory


try:
    data, outlets, inventory = load_data()
except FileNotFoundError as error:
    st.error(
        "找不到資料檔。請確認 app.py 與 data 資料夾在同一層，且 data 資料夾內有 "
        "sales receipts.csv、product.csv、sales_outlet.csv、pastry inventory.csv。"
    )
    st.code(str(error))
    st.stop()

st.title("咖啡門市商品營收與庫存分析")
st.markdown(
    "**期末報告主題：哪類商品帶來最多營收？門市與每日表現如何？糕點庫存有哪些改善機會？**"
)
st.write(
    "本報告以教授提供的交易、商品、門市與糕點庫存 CSV 為資料來源，"
    "依 Pandas 整理及分析，再用 Matplotlib、Seaborn 和 Streamlit 呈現結果。"
)

# Streamlit 側邊欄互動控制：呼應課堂 selectbox / slider 範例
st.sidebar.header("分析條件")
valid_dates = data["transaction_date"].dropna()
if valid_dates.empty:
    st.error("交易日期欄沒有可用資料，請檢查 sales receipts.csv。")
    st.stop()
min_date = valid_dates.min().date()
max_date = valid_dates.max().date()
selected_dates = st.sidebar.slider(
    "選擇交易日期範圍",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
)
store_ids = sorted(data["sales_outlet_id"].dropna().astype(int).unique().tolist())
store_options = ["全部門市"] + [str(store_id) for store_id in store_ids]
selected_store = st.sidebar.selectbox("選擇門市", store_options)
category_options = ["全部類別"] + sorted(data["商品類別"].dropna().unique().tolist())
selected_category = st.sidebar.selectbox("選擇商品類別", category_options)

# Pandas .loc 條件篩選
filtered = data.loc[
    data["transaction_date"].dt.date.between(selected_dates[0], selected_dates[1])
].copy()
if selected_store != "全部門市":
    filtered = filtered.loc[filtered["sales_outlet_id"] == int(selected_store)]
if selected_category != "全部類別":
    filtered = filtered.loc[filtered["商品類別"] == selected_category]

if filtered.empty:
    st.warning("目前篩選條件沒有交易資料，請調整日期、門市或商品類別。")
    st.stop()

# groupby + agg：先算商品類別營收與數量，再依營收排序
category_summary = (
    filtered.dropna(subset=["商品類別", "line_item_amount"])
    .groupby("商品類別", observed=True, as_index=False)
    .agg(營收=("line_item_amount", "sum"), 銷售數量=("quantity", "sum"), 明細筆數=("line_item_amount", "count"))
    .sort_values("營收", ascending=False)
)
revenue_total = filtered["line_item_amount"].sum()
line_count = len(filtered)
top_category = category_summary.iloc[0]
category_share = top_category["營收"] / revenue_total if revenue_total else 0

st.header("一、分析摘要")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("篩選後營收", f"{revenue_total:,.2f}")
metric2.metric("交易明細筆數", f"{line_count:,}")
metric3.metric("營收最高類別", str(top_category["商品類別"]), f"占篩選營收 {category_share:.1%}")
st.caption("金額沿用原始資料的單位；明細筆數是銷售列數，不等同不重複交易數。")

st.subheader("商品類別營收排名")
left, right = st.columns([1.15, 1])
with left:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(category_summary["商品類別"], category_summary["營收"], color="#2878B5")
    ax.set_title("Revenue by Product Category")
    ax.set_xlabel("商品類別")
    ax.set_ylabel("營收（原始資料單位）")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
with right:
    table = category_summary.copy()
    table["營收占比"] = table["營收"] / revenue_total if revenue_total else 0
    table["營收占比"] = table["營收占比"].map(lambda value: f"{value:.1%}")
    st.dataframe(table, hide_index=True, use_container_width=True)

# Full-data result: stable finding for report, separate from sidebar selections
all_category = (
    data.dropna(subset=["商品類別", "line_item_amount"])
    .groupby("商品類別", observed=True)["line_item_amount"]
    .sum()
    .sort_values(ascending=False)
)
all_total = data["line_item_amount"].sum()
all_top = all_category.index[0]
all_top_share = all_category.iloc[0] / all_total
st.info(
    f"完整資料的主要發現：{all_top}類營收最高，為 {all_category.iloc[0]:,.2f}，"
    f"占總營收 {all_top_share:.1%}。可用側邊欄查看特定門市、日期或商品類別。"
)

st.header("二、商品銷售結構")
product_summary = (
    filtered.dropna(subset=["product", "line_item_amount"])
    .groupby("product", as_index=False)
    .agg(營收=("line_item_amount", "sum"), 銷售數量=("quantity", "sum"))
    .sort_values("營收", ascending=False)
    .head(10)
    .sort_values("營收", ascending=True)
)
product_col1, product_col2 = st.columns([1.2, 1])
with product_col1:
    st.subheader("營收前十名商品")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(product_summary["product"], product_summary["營收"], color="#53A451")
    ax.set_xlabel("營收（原始資料單位）")
    ax.set_ylabel("商品")
    ax.set_title("Top 10 Products by Revenue")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
with product_col2:
    st.subheader("前十名商品明細")
    st.dataframe(product_summary.rename(columns={"product": "商品名稱"}), hide_index=True, use_container_width=True)

st.markdown(
    "**解讀方式：**類別總營收可以指出主要營收來源；前十名商品則能進一步看出哪些具體品項值得持續追蹤。"
    "營收高不等於毛利高，實際補貨與淘汰決策還要看成本、毛利和缺貨情況。"
)

st.header("三、門市與日期趨勢")
store_data = filtered.merge(outlets, on="sales_outlet_id", how="left")
store_summary = (
    store_data.groupby(["sales_outlet_id", "商圈"], as_index=False)
    .agg(營收=("line_item_amount", "sum"), 銷售數量=("quantity", "sum"))
    .sort_values("營收", ascending=False)
)
by_store, daily_col = st.columns([1, 1.2])
with by_store:
    st.subheader("各門市營收")
    store_summary["門市標籤"] = store_summary.apply(
        lambda row: f"門市 {int(row['sales_outlet_id'])}｜{row['商圈']}", axis=1
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(store_summary["門市標籤"], store_summary["營收"], color="#E19C24")
    ax.set_ylabel("營收（原始資料單位）")
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Revenue by Store")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.dataframe(store_summary[["sales_outlet_id", "商圈", "營收", "銷售數量"]].rename(columns={"sales_outlet_id": "門市"}), hide_index=True, use_container_width=True)
with daily_col:
    st.subheader("每日營收趨勢")
    daily = filtered.dropna(subset=["transaction_date", "line_item_amount"]).copy()
    daily["日期"] = daily["transaction_date"].dt.date
    daily = (
        daily.groupby("日期", as_index=False)
        .agg(營收=("line_item_amount", "sum"))
    )
    daily["日期"] = pd.to_datetime(daily["日期"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data=daily, x="日期", y="營收", marker="o", ax=ax)
    ax.set_title("Daily Revenue")
    ax.set_xlabel("日期")
    ax.set_ylabel("每日營收")
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# Daily weekday average avoids comparing weekday totals with unequal number of dates
weekday_daily = daily.copy()
weekday_daily["weekday"] = weekday_daily["日期"].dt.day_name()
weekday_summary = (
    weekday_daily.groupby("weekday", as_index=False)
    .agg(平均每日營收=("營收", "mean"), 日期數=("營收", "count"))
)
weekday_summary["weekday"] = pd.Categorical(weekday_summary["weekday"], categories=WEEKDAY_ORDER, ordered=True)
weekday_summary = weekday_summary.sort_values("weekday")
weekday_summary["星期"] = weekday_summary["weekday"].map(WEEKDAY_ZH)
st.subheader("星期別平均每日營收")
fig, ax = plt.subplots(figsize=(10, 4))
sns.barplot(data=weekday_summary, x="星期", y="平均每日營收", color="#6B8E23", ci=None, ax=ax)
ax.set_xlabel("星期")
ax.set_ylabel("平均每日營收")
ax.set_title("Average Daily Revenue by Weekday")
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption("星期比較使用每日平均值，避免因某星期在資料期間出現 4 天、另一星期出現 5 天而直接比較總和。")

st.header("四、糕點庫存與耗損")
st.markdown("糕點庫存表的日期範圍較短，以下只描述庫存檔實際涵蓋的期間，不與整月交易總額直接比較。")
inv_filtered = inventory.loc[
    inventory["transaction_date"].dt.date.between(selected_dates[0], selected_dates[1])
].copy()
if selected_store != "全部門市":
    inv_filtered = inv_filtered.loc[inv_filtered["sales_outlet_id"] == int(selected_store)]
if not inv_filtered.empty:
    stock_total = inv_filtered["start_of_day"].sum()
    waste_total = inv_filtered["waste"].sum()
    sold_total = inv_filtered["quantity_sold"].sum()
    weighted_waste = waste_total / stock_total if stock_total else 0
    i1, i2, i3 = st.columns(3)
    i1.metric("期初糕點數量", f"{stock_total:,.0f}")
    i2.metric("記錄耗損數量", f"{waste_total:,.0f}")
    i3.metric("耗損／期初數量", f"{weighted_waste:.1%}")

    waste_by_product = (
        inv_filtered.groupby("product", as_index=False)
        .agg(期初數量=("start_of_day", "sum"), 銷售數量=("quantity_sold", "sum"), 耗損數量=("waste", "sum"))
    )
    waste_by_product["耗損率"] = waste_by_product["耗損數量"] / waste_by_product["期初數量"].replace(0, pd.NA)
    top_waste = waste_by_product.sort_values("耗損率", ascending=False).head(8).sort_values("耗損率")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=top_waste, x="耗損率", y="product", color="#C66A4A", ci=None, ax=ax)
    ax.set_xlabel("耗損率（耗損數量 ÷ 期初數量）")
    ax.set_ylabel("糕點品項")
    ax.set_title("Pastry Items with Highest Waste Rate")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.dataframe(waste_by_product.sort_values("耗損率", ascending=False).rename(columns={"product": "糕點品項"}), hide_index=True, use_container_width=True)
else:
    st.info("目前選取的日期或門市在糕點庫存表中沒有紀錄。庫存表涵蓋日期早於交易表的完整期間。")

st.header("五、促銷標記檢視")
promo_data = filtered.dropna(subset=["promo_item_yn", "line_item_amount"]).copy()
if not promo_data.empty:
    promo_summary = (
        promo_data.groupby("promo_item_yn", as_index=False)
        .agg(營收=("line_item_amount", "sum"), 明細筆數=("line_item_amount", "count"), 平均明細金額=("line_item_amount", "mean"))
    )
    promo_summary["明細占比"] = promo_summary["明細筆數"] / promo_summary["明細筆數"].sum()
    promo_display = promo_summary.copy()
    promo_display["明細占比"] = promo_display["明細占比"].map(lambda value: f"{value:.1%}")
    st.dataframe(promo_display.rename(columns={"promo_item_yn": "促銷標記"}), hide_index=True, use_container_width=True)
    promo_lines = int(promo_summary.loc[promo_summary["promo_item_yn"] == "Y", "明細筆數"].sum())
    st.caption(
        f"促銷標記為 Y 的明細有 {promo_lines:,} 筆。這只能描述促銷標記明細在資料中的比例，"
        "不能直接證明促銷造成營收增加；比較促銷效果還需控制商品、日期、價格等條件。"
    )

st.header("六、從分析到營運建議")
st.markdown(
    "1. **飲料優先補貨與缺貨監控：**飲料類是主要營收來源，可追蹤前十名飲品、尖峰日期和缺貨紀錄，設定重點原料補貨檢查。\n"
    "2. **對糕點耗損做小規模調整：**先針對耗損率偏高的品項試行較小批次或分時補烤，逐日記錄銷量與耗損，再評估是否延續。\n"
    "3. **按日期安排人力和備貨：**每日與星期別圖表可用來提出待驗證的排班假設；因為只有 29 天資料，建議先試行並用後續月份驗證。\n"
    "4. **補充成本資料再看利潤：**目前圖表比較的是銷售金額，不是毛利；加入成本、折扣和報廢成本後，才能做更完整的商品決策。"
)

st.header("七、課堂方法如何用在本報告")
with st.expander("展開查看 Pandas、Matplotlib、Seaborn、Streamlit 對照"):
    st.markdown(
        "- **Pandas IO：**`read_csv()` 讀取指定欄位，`to_datetime()` 和 `to_numeric()` 整理日期與數字。\n"
        "- **資料選取與型態：**使用 `.loc[]` 篩選日期、門市與類別，並將商品類別轉為 `category`。\n"
        "- **Merge：**使用 `merge()` 以 `product_id` 合併收據與商品表，再用 `sales_outlet_id` 連接門市商圈。\n"
        "- **GroupBy：**使用 `groupby()`、`agg()`、`sum()`、`mean()` 將明細轉成類別、商品、門市、日期與星期摘要。\n"
        "- **Categorical：**將星期設定為有順序的類別，確保圖表依週一到週日排列。\n"
        "- **Matplotlib：**使用 `subplots()`、`bar()`、`barh()`、座標軸標籤和標題繪製比較圖。\n"
        "- **Seaborn：**使用 `lineplot()` 看每日趨勢，使用 `barplot()` 比較星期和糕點耗損。\n"
        "- **Streamlit：**使用 `set_page_config()`、`title()`、側邊欄 `selectbox()`／`slider()`、`dataframe()`、`metric()`、`pyplot()` 與 `expander()` 呈現互動報告。"
    )

st.header("八、資料範圍與限制")
st.markdown(
    "- 銷售收據涵蓋 2019/4/1 至 2019/4/29，交易資料中實際出現的門市為 3、5、8 號。\n"
    "- 糕點庫存表只涵蓋 2019/4/1 至 2019/4/9，因此耗損分析只代表這 9 天的紀錄。\n"
    "- `line_item_amount` 是銷售金額；沒有商品成本時不能把營收解讀成獲利。\n"
    "- 本報告不以 `transaction_id` 單獨計算交易數，因為識別碼是否跨門市及日期唯一需要先確認；改以明細筆數呈現資料量。\n"
    "- 促銷標記資料量有限，不能只用促銷與非促銷金額差異推論促銷成效。\n"
    "- 銷售目標表涵蓋門市多於交易收據；目標與實際營收的口徑需要確認後，才適合計算達成率。"
)

st.header("九、結論")
st.markdown("結論：")
script_sections = [
    (
        "9:15–10:00｜結論",
        "綜合分析結果，飲料類是這段資料期間的主要營收來源，約占總營收 77.3%；"
        "三家門市營收相近。糕點庫存資料顯示部分品項耗損較高，值得進一步追蹤。"
        "我們建議優先留意熱門飲料供貨，並小規模調整高耗損糕點的備貨量。"
        "由於資料期間有限且沒有成本資料，這些發現仍需用後續資料驗證。"
    ),]
for heading, text in script_sections:
    with st.expander(heading):
        st.write(text)

st.subheader("小組分工（請填組員姓名）")
st.markdown(
    "| 工作內容 | 組員 |\n|---|---|\n"
    "| 資料欄位檢查與清理 | u1331021沈侑增|\n"
    "| Pandas 合併與統計 | u1331056戴維樂 |\n"
    "| 圖表與結果解讀 | 陳奕勳 |\n"
    "| Streamlit 頁面與程式整合 | 簡采煜 |\n"
    "| 營運建議與口頭報告 | 共同 |\n\n"
)