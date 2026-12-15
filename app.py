import streamlit as st
import pandas as pd
import plotly.express as px
from scipy.stats import pearsonr, false_discovery_control

st.set_page_config(
    page_title="最低賃金と給与額の相関分析",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("analysis_data.csv")

df = load_data()

industries = df["業種"].unique().tolist()
educations = df["学歴"].unique().tolist()
genders = df["男女"].unique().tolist()

st.title("都道府県別 最低賃金と給与額の相関分析")
st.caption("令和4年（2022年）賃金構造基本統計調査")

def correlation_level(r):
    value = abs(r)

    if value >= 0.7:
        level = "強い"
    elif value >= 0.4:
        level = "中程度の"
    elif value >= 0.2:
        level = "弱い"
    else:
        return "ほとんど相関なし"

    direction = "正" if r > 0 else "負"

    return level + direction + "の相関"


def calculate(target):
    valid = target.dropna(
        subset=["所定内給与額", "最低賃金"]
    )

    if (
        len(valid) < 3
        or valid["所定内給与額"].nunique() < 2
        or valid["最低賃金"].nunique() < 2
    ):
        return valid, None, None

    r, p = pearsonr(
        valid["最低賃金"],
        valid["所定内給与額"]
    )

    return valid, r, p


st.sidebar.header("分析条件の設定")

selected_industry = st.sidebar.selectbox(
    "業種",
    industries
)

selected_education = st.sidebar.selectbox(
    "学歴",
    educations
)

selected_gender = st.sidebar.selectbox(
    "男女",
    genders
)

selected_region = st.sidebar.selectbox(
    "注目する地域",
    ["指定なし"] + df["地域"].unique().tolist()
)

st.sidebar.divider()

st.sidebar.write("分析年度：2022年")
st.sidebar.write("相関係数：ピアソンの積率相関係数")
st.sidebar.write("有意水準：5%")

target = df[
    (df["業種"] == selected_industry)
    & (df["学歴"] == selected_education)
    & (df["男女"] == selected_gender)
]

valid, r, p = calculate(target)

tab1, tab2, tab3, tab4 = st.tabs([
    "相関分析",
    "都道府県ランキング",
    "全条件の分析",
    "データ・分析方法"
])

with tab1:
    st.subheader("分析結果")

    st.write(
        f"業種：{selected_industry}　｜　"
        f"学歴：{selected_education}　｜　"
        f"男女：{selected_gender}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "相関係数",
        f"{r:.4f}" if r is not None else "計算不可"
    )

    col2.metric(
        "p値",
        f"{p:.4g}" if p is not None else "計算不可"
    )

    col3.metric(
        "分析対象地域",
        f"{len(valid)} / 47"
    )

    col4.metric(
        "欠損値による除外",
        f"{len(target) - len(valid)} 地域"
    )

    if r is not None:
        st.info(correlation_level(r))

        if p < 0.05:
            st.success("統計的に有意な相関が認められます")
        else:
            st.warning("統計的に有意な相関は確認できません")

        graph_data = valid.copy()

        graph_data["注目地域"] = graph_data["地域"].apply(
            lambda x: "選択地域"
            if x == selected_region
            else "その他の地域"
        )

        fig = px.scatter(
            graph_data,
            x="最低賃金",
            y="所定内給与額",
            hover_name="地域",
            color="注目地域",
            title="最低賃金と所定内給与額の散布図",
            labels={
                "最低賃金": "最低賃金（円／時）",
                "所定内給与額": "所定内給与額（円／月）"
            },
            color_discrete_map={
                "選択地域": "#EF4444",
                "その他の地域": "#2563EB"
            }
        )

        x = valid["最低賃金"]
        y = valid["所定内給与額"]

        slope = x.cov(y) / x.var()
        intercept = y.mean() - slope * x.mean()

        fig.add_scatter(
            x=[x.min(), x.max()],
            y=[
                slope * x.min() + intercept,
                slope * x.max() + intercept
            ],
            mode="lines",
            name="回帰直線"
        )

        fig.update_traces(marker=dict(size=10))
        fig.update_layout(height=550)

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning(
            "有効なデータが不足しているか、"
            "値に変動がないため相関係数を計算できません。"
        )

    if selected_region != "指定なし":
        st.subheader(f"{selected_region}のデータ")

        region_data = target[
            target["地域"] == selected_region
        ]

        st.dataframe(
            region_data[
                ["地域", "所定内給与額", "最低賃金"]
            ],
            hide_index=True,
            use_container_width=True
        )


with tab2:
    st.subheader("都道府県別 所定内給与額ランキング")

    ranking = valid[
        ["地域", "所定内給与額", "最低賃金"]
    ].sort_values(
        "所定内給与額",
        ascending=False
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "順位",
        ranking["所定内給与額"].rank(
            method="min",
            ascending=False
        ).astype(int)
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.dataframe(
            ranking,
            hide_index=True,
            use_container_width=True,
            height=700,
            column_config={
                "所定内給与額": st.column_config.NumberColumn(
                    "所定内給与額（月給）",
                    format="%d 円"
                ),
                "最低賃金": st.column_config.NumberColumn(
                    "最低賃金（時給）",
                    format="%d 円"
                )
            }
        )

    with col2:
        fig = px.bar(
            ranking,
            x="所定内給与額",
            y="地域",
            orientation="h",
            color="所定内給与額",
            color_continuous_scale="Blues",
            hover_data=["最低賃金"],
            title="都道府県別給与ランキング"
        )

        fig.update_layout(
            height=max(400, len(ranking) * 24),
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.download_button(
        "ランキングをCSVでダウンロード",
        ranking.to_csv(index=False).encode("utf-8-sig"),
        file_name="ranking.csv",
        mime="text/csv"
    )


@st.cache_data
def all_analysis(data):
    results = []

    for industry in industries:
        for education in educations:
            for gender in genders:

                target = data[
                    (data["業種"] == industry)
                    & (data["学歴"] == education)
                    & (data["男女"] == gender)
                ]

                valid, r, p = calculate(target)

                results.append([
                    industry,
                    education,
                    gender,
                    len(valid),
                    len(target) - len(valid),
                    r,
                    p
                ])

    result = pd.DataFrame(
        results,
        columns=[
            "業種",
            "学歴",
            "男女",
            "分析対象数",
            "欠損数",
            "相関係数",
            "p値"
        ]
    )

    mask = result["p値"].notna()

    result["補正p値"] = float("nan")

    if mask.any():
        result.loc[mask, "補正p値"] = (
            false_discovery_control(
                result.loc[mask, "p値"].to_numpy(),
                method="bh"
            )
        )

    result["相関係数の絶対値"] = (
        result["相関係数"].abs()
    )

    result["統計的有意性"] = result["p値"].apply(
        lambda p: "計算不可"
        if pd.isna(p)
        else "あり" if p < 0.05 else "なし"
    )

    return result.sort_values(
        "相関係数の絶対値",
        ascending=False
    )


with tab3:
    st.subheader("全357条件の相関分析")

    result = all_analysis(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("全条件数", len(result))

    col2.metric(
        "計算可能な条件数",
        result["相関係数"].notna().sum()
    )

    col3.metric(
        "有意な相関",
        (result["p値"] < 0.05).sum()
    )

    col4.metric(
        "多重検定補正後の有意な相関",
        (result["補正p値"] < 0.05).sum()
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        filter_industry = st.selectbox(
            "業種で絞り込む",
            ["すべて"] + industries
        )

    with col2:
        filter_education = st.selectbox(
            "学歴で絞り込む",
            ["すべて"] + educations
        )

    with col3:
        filter_gender = st.selectbox(
            "男女で絞り込む",
            ["すべて"] + genders
        )

    min_regions = st.slider(
        "最低分析対象地域数",
        3,
        47,
        3
    )

    significant_only = st.checkbox(
        "統計的に有意な条件のみ表示"
    )

    corrected_only = st.checkbox(
        "多重検定補正後も有意な条件のみ表示"
    )

    filtered = result[
        result["分析対象数"] >= min_regions
    ].copy()

    if filter_industry != "すべて":
        filtered = filtered[
            filtered["業種"] == filter_industry
        ]

    if filter_education != "すべて":
        filtered = filtered[
            filtered["学歴"] == filter_education
        ]

    if filter_gender != "すべて":
        filtered = filtered[
            filtered["男女"] == filter_gender
        ]

    if significant_only:
        filtered = filtered[
            filtered["p値"] < 0.05
        ]

    if corrected_only:
        filtered = filtered[
            filtered["補正p値"] < 0.05
        ]

    st.dataframe(
        filtered.drop(columns=["相関係数の絶対値"]),
        hide_index=True,
        use_container_width=True,
        height=600
    )

    st.download_button(
        "全分析結果をCSVでダウンロード",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="all_correlation.csv",
        mime="text/csv"
    )


with tab4:
    st.subheader("使用データ")

    st.write("令和4年 賃金構造基本統計調査")
    st.write("令和4年度 地域別最低賃金額一覧")

    st.subheader("データの概要")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("都道府県", 47)
    col2.metric("業種", len(industries))
    col3.metric("学歴", len(educations))
    col4.metric("男女区分", len(genders))

    st.subheader("欠損値の取り扱い")

    st.markdown("""
    - 「-」や空欄は欠損値として扱う。
    - 欠損値を0円に置き換えない。
    - 欠損値がある地域は該当条件の相関分析から除外する。
    - 分析対象地域数と除外数を表示する。
    """)

    st.subheader("分析方法")

    st.markdown("""
    - ピアソンの積率相関係数を使用する。
    - 有意水準は5%とする。
    - 所定内給与額は月給、最低賃金は時給とする。
    - 有効なデータが3地域未満の場合は計算しない。
    - 多重検定にはBenjamini-Hochberg法を使用する。
    - 相関関係は因果関係を意味しない。
    - 給与の調査時点と最低賃金の改定時点には差がある。
    """)

    st.subheader("分析用データ")

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        height=500
    )

    st.download_button(
        "分析用データをダウンロード",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="analysis_data.csv",
        mime="text/csv"
    )