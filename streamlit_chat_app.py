import os
import json
import requests
from typing import Dict, Tuple, List

import pandas as pd
import numpy as np
import streamlit as st


#
# Streamlit application for the "AI 비밀상담사" competition.
#
# This app lets a user select a store from the provided master file, run an
# automated diagnostic report based off the competition's archetype framework,
# and then chat with an AI assistant (GPT‑4o) about the store.  The assistant
# uses both the aggregated store metrics and the archetype classification to
# craft its responses.  When the user asks for a marketing strategy, the app
# first proposes several broad directions (e.g. SNS, loyalty program) and then
# invokes the LLM again to produce a detailed plan tailored to the chosen
# direction and the store's characteristics.
#
# The classification logic is derived from the report "AI 비밀상담사 대회 데이터 분석":
#
#     A. 뜨내기손님중심형  – 유동 고객 비중이 높고 재방문률이 낮은 점포
#     B. SNS 성지형        – 젊은 여성 고객 비중이 높아 SNS 영향력이 큰 점포
#     C. 배달의존형        – 배달 매출 비중이 매우 높은 점포
#     D. 밑빠진독유형      – 거주 고객 비중은 높은데 재방문률이 낮은 점포
#     E. 라이징스타형      – 신규 고객 비중이 높고 재방문률이 상승 중인 점포 (단순 근사)
#     F. 오피스상권붙박이형– 직장 고객 비중이 높아 평일 매출은 높지만 주말 매출이 낮은 점포
#     G. 동네사랑방형      – 거주 고객 비중과 재방문률이 모두 높은 점포
#     H. 저무는노포형      – 오래 운영되어 있지만 최근 매출이 감소하는 매장
#     I. 특정세대전문형    – 특정 성별/연령대 비중이 70% 이상인 점포
#
# Any store that does not meet the thresholds above is labelled "Unknown".

# -------------------------------
# Data loading and caching
# -------------------------------

@st.cache_data(show_spinner=False)
def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three provided CSV datasets and perform basic cleaning.

    This function reads the master, operations and customer CSVs from the
    application directory, applies the appropriate encodings, replaces the
    sentinel value ``-999999.9`` with ``NaN`` and attempts to coerce
    numeric columns to floating point.  Converting object columns to
    numeric upfront prevents accidental string concatenation or other
    mis‑interpretation during aggregation (which previously caused some
    metrics to display extremely large values).

    Returns:
        master_df: basic store information (dataset 1)
        ops_df:    monthly operations/transaction metrics (dataset 2)
        cust_df:   monthly customer composition metrics (dataset 3)
    """
    data_dir = os.path.join(os.path.dirname(__file__), '.')
    master_path = os.path.join(data_dir, 'big_data_set1_f.csv')
    ops_path = os.path.join(data_dir, 'big_data_set2_f.csv')
    cust_path = os.path.join(data_dir, 'big_data_set3_f.csv')

    # Read CSVs using proper encodings.  low_memory=False prevents pandas
    # from guessing dtypes per chunk (which can produce mixed types).
    master_df = pd.read_csv(master_path, encoding='cp949', low_memory=False)
    ops_df = pd.read_csv(ops_path, encoding='cp949', low_memory=False)
    cust_df = pd.read_csv(cust_path, encoding='utf-8', low_memory=False)

    # Replace sentinel values (–999999.9) with NaN for numeric analysis
    sentinel = -999999.9
    ops_df.replace(sentinel, np.nan, inplace=True)
    cust_df.replace(sentinel, np.nan, inplace=True)

    # Helper to coerce object columns to numeric where appropriate.  We
    # preserve identifier and categorical fields by skipping columns
    # explicitly known to be non‑numeric (such as IDs, dates and
    # descriptive strings).
    def _coerce_numeric(df: pd.DataFrame, skip_cols: List[str]) -> pd.DataFrame:
        for col in df.columns:
            if col in skip_cols:
                continue
            # Only attempt conversion on object dtypes; numeric
            # dtypes are left untouched.
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    # Identify non‑numeric columns for each dataset
    master_skip = ['ENCODED_MCT', 'MCT_NM', 'MCT_BSE_AR', 'MCT_SIGUNGU_NM',
                   'HPSN_MCT_ZCD_NM', 'HPSN_MCT_BZN_CD_NM', 'ARE_D', 'TA_YM']
    ops_skip = ['ENCODED_MCT', 'TA_YM', 'MCT_OPE_MS_CN']
    cust_skip = ['ENCODED_MCT', 'TA_YM']

    ops_df = _coerce_numeric(ops_df, ops_skip)
    cust_df = _coerce_numeric(cust_df, cust_skip)

    return master_df, ops_df, cust_df


@st.cache_data(show_spinner=False)
def compute_benchmarks(ops_df: pd.DataFrame, cust_df: pd.DataFrame) -> Dict[str, float]:
    """Compute median benchmarks for key metrics across all stores.

    Args:
        ops_df: operations dataframe
        cust_df: customer composition dataframe
    Returns:
        dict mapping metric name to median value
    """
    benchmarks = {}
    # Define metrics for benchmarking
    # Delivery ratio (DLV_SAA_RAT)
    benchmarks['delivery_median'] = ops_df['DLV_SAA_RAT'].median(skipna=True)
    # Revisit ratio (MCT_UE_CLN_REU_RAT)
    benchmarks['revisit_median'] = cust_df['MCT_UE_CLN_REU_RAT'].median(skipna=True)
    # New customer ratio (MCT_UE_CLN_NEW_RAT)
    benchmarks['new_median'] = cust_df['MCT_UE_CLN_NEW_RAT'].median(skipna=True)
    return benchmarks


@st.cache_data(show_spinner=False)
def aggregate_store_metrics(store_id: str, ops_df: pd.DataFrame, cust_df: pd.DataFrame) -> Dict[str, float]:
    """Aggregate monthly metrics for a specific store across available months.

    In addition to simple averages, this function computes several derived
    indicators needed for the archetype classification rules defined in the
    competition report.  These include trends in revisit and sales ratios,
    an estimate of the store's operating category (based on the categorical
    variable ``MCT_OPE_MS_CN``), and the maximum age/gender skew across
    categories.  If insufficient data is available for a given metric the
    resulting value will be ``np.nan``.

    Args:
        store_id: anonymized store identifier (ENCODED_MCT)
        ops_df: operations dataframe
        cust_df: customer composition dataframe
    Returns:
        Dictionary of aggregated metrics used for classification and display.
    """
    metrics: Dict[str, float] = {}
    # Filter data for the given store
    ops_store = ops_df[ops_df['ENCODED_MCT'] == store_id]
    cust_store = cust_df[cust_df['ENCODED_MCT'] == store_id]

    # --- Basic averages ---
    metrics['delivery_ratio'] = ops_store['DLV_SAA_RAT'].mean(skipna=True)
    metrics['rc_flp'] = cust_store['RC_M1_SHC_FLP_UE_CLN_RAT'].mean(skipna=True)
    metrics['rc_rsd'] = cust_store['RC_M1_SHC_RSD_UE_CLN_RAT'].mean(skipna=True)
    metrics['rc_wp'] = cust_store['RC_M1_SHC_WP_UE_CLN_RAT'].mean(skipna=True)
    metrics['revisit_ratio'] = cust_store['MCT_UE_CLN_REU_RAT'].mean(skipna=True)
    metrics['new_ratio'] = cust_store['MCT_UE_CLN_NEW_RAT'].mean(skipna=True)
    # Female young (10–20 + 30) ratio; handle missing columns gracefully
    cols_female_young = [c for c in ['M12_FME_1020_RAT', 'M12_FME_30_RAT', 'M12_FME_3040_RAT'] if c in cust_store.columns]
    if cols_female_young:
        metrics['female_young'] = cust_store[cols_female_young].sum(axis=1).mean(skipna=True)
    else:
        metrics['female_young'] = np.nan
    # Male 50+60 ratio
    cols_male_senior = [c for c in ['M12_MAL_50_RAT', 'M12_MAL_60_RAT', 'M12_MAL_5060_RAT'] if c in cust_store.columns]
    if cols_male_senior:
        metrics['male_senior'] = cust_store[cols_male_senior].sum(axis=1).mean(skipna=True)
    else:
        metrics['male_senior'] = np.nan
    # Female 50+60 ratio (used for I-type detection)
    cols_female_senior = [c for c in ['M12_FME_50_RAT', 'M12_FME_60_RAT', 'M12_FME_5060_RAT'] if c in cust_store.columns]
    if cols_female_senior:
        metrics['female_senior'] = cust_store[cols_female_senior].sum(axis=1).mean(skipna=True)
    else:
        metrics['female_senior'] = np.nan

    # --- Trend calculations ---
    # Revisit trend: difference between average of last 3 months and previous 3 months
    metrics['revisit_trend'] = np.nan
    if not cust_store.empty and 'TA_YM' in cust_store.columns:
        # Ensure proper sorting by year-month; convert to string then int for ordering
        cust_sorted = cust_store.sort_values('TA_YM')
        revisit_series = cust_sorted['MCT_UE_CLN_REU_RAT'].dropna().reset_index(drop=True)
        if len(revisit_series) >= 6:
            last3 = revisit_series.iloc[-3:].mean()
            prev3 = revisit_series.iloc[-6:-3].mean()
            metrics['revisit_trend'] = last3 - prev3
    # Sales trend: similar logic using M12_SME_RY_SAA_PCE_RT or fallback variable
    metrics['sales_trend'] = np.nan
    sales_col_candidates = ['M12_SME_RY_SAA_PCE_RT', 'M12_SME_RY_SAA_RAT', 'M12_SME_RY_SAA_PCE_RAT']
    sales_col = next((c for c in sales_col_candidates if c in ops_store.columns), None)
    if sales_col is not None:
        ops_sorted = ops_store.sort_values('TA_YM')
        sales_series = ops_sorted[sales_col].dropna().reset_index(drop=True)
        if len(sales_series) >= 6:
            last3 = sales_series.iloc[-3:].mean()
            prev3 = sales_series.iloc[-6:-3].mean()
            metrics['sales_trend'] = last3 - prev3

    # --- Operating months / category scoring ---
    # The report uses the MCT_OPE_MS_CN categorical variable (e.g., '1_...', '2_...', ..., '6_...').
    # We convert the leading digit to a numeric score and compute the mean.
    metrics['ope_cat_mean'] = np.nan
    if 'MCT_OPE_MS_CN' in ops_store.columns:
        def parse_ope(val):
            if pd.isna(val):
                return np.nan
            try:
                # Strings like '1_10이하', '6_90%초과' – extract leading digit
                return float(str(val).split('_')[0])
            except Exception:
                try:
                    return float(val)
                except Exception:
                    return np.nan
        numeric_vals = ops_store['MCT_OPE_MS_CN'].map(parse_ope)
        if not numeric_vals.empty:
            metrics['ope_cat_mean'] = numeric_vals.mean(skipna=True)

    # --- Max age/gender skew ---
    metrics['max_age_gender_ratio'] = np.nan
    # Collect all possible age/gender ratio columns present in the customer dataframe
    age_gender_cols = [c for c in cust_store.columns if c.startswith('M12_') and c.endswith('_RAT')]
    # Exclude combined ratios (to avoid double counting) but include all if few available
    if age_gender_cols:
        # Compute row-wise sums for each individual ratio column
        # Then average across months and take the maximum ratio
        # This identifies whether a single demographic exceeds 70%
        monthly_means = cust_store[age_gender_cols].mean(skipna=True)
        if not monthly_means.empty:
            metrics['max_age_gender_ratio'] = monthly_means.max()

    return metrics


def classify_archetype(metrics: Dict[str, float]) -> Tuple[str, str, str]:
    """Classify a store into an archetype based on its aggregated metrics.

    This function implements the nine archetypes (A–I) described in the
    competition report.  It evaluates conditions in order of specificity.

    Returns:
        (code, korean_name, description)
    """
    flp = metrics.get('rc_flp', np.nan)
    reu = metrics.get('revisit_ratio', np.nan)
    female_young = metrics.get('female_young', np.nan)
    delivery = metrics.get('delivery_ratio', np.nan)
    rsd = metrics.get('rc_rsd', np.nan)
    new = metrics.get('new_ratio', np.nan)
    wp = metrics.get('rc_wp', np.nan)
    male_senior = metrics.get('male_senior', np.nan)
    female_senior = metrics.get('female_senior', np.nan)
    revisit_trend = metrics.get('revisit_trend', np.nan)
    sales_trend = metrics.get('sales_trend', np.nan)
    ope_cat_mean = metrics.get('ope_cat_mean', np.nan)
    max_age_gender = metrics.get('max_age_gender_ratio', np.nan)

    # Apply thresholds in order of priority
    # A: Floating population high, revisit low
    # Thresholds are expressed in percentage points (0–100 scale)
    if pd.notna(flp) and pd.notna(reu) and flp > 60.0 and reu < 20.0:
        return ('A', '뜨내기손님중심형', '유동 고객 비중이 높고 재방문율이 낮은 매장')
    # B: Young female dominant
    if pd.notna(female_young) and female_young > 50.0:
        return ('B', 'SNS 성지형', '20~30대 여성 고객 비중이 매우 높은 매장')
    # C: Delivery dependent
    if pd.notna(delivery) and delivery > 70.0:
        return ('C', '배달의존형', '배달 매출 비중이 매우 높은 매장')
    # D: Residential high but revisit very low
    if pd.notna(reu) and pd.notna(rsd) and reu < 15.0 and rsd > 40.0:
        return ('D', '밑빠진독유형', '거주 고객 비중은 높은데 재방문율이 낮은 매장')
    # E: Rising star – high new customer ratio and revisit trending upwards
    if pd.notna(new) and pd.notna(revisit_trend) and new > 50.0 and revisit_trend > 0:
        return ('E', '라이징스타형', '신규 고객 비중이 높고 재방문율이 증가 추세인 매장')
    # F: Office district stalwart – workplace dominant
    if pd.notna(wp) and wp > 50.0:
        return ('F', '오피스상권붙박이형', '직장 고객 비중이 높아 평일 매출은 높지만 주말 매출은 낮은 매장')
    # G: Neighborhood hub – residential and revisit both high
    if pd.notna(rsd) and pd.notna(reu) and rsd > 60.0 and reu > 40.0:
        return ('G', '동네사랑방형', '거주 고객 비중과 재방문율이 모두 높은 매장')
    # H: Fading old favourite – long history (top 10%) but declining sales
    if pd.notna(ope_cat_mean) and pd.notna(sales_trend):
        # consider top 10% if average category >= 5.5 (approximate for categories labelled 6)
        if ope_cat_mean >= 5.5 and sales_trend < 0:
            return ('H', '저무는노포형', '오랜 기간 운영해 온 매장이지만 최근 매출 추세가 하락하는 매장')
    # I: Single demographic specialist – one age/gender > 70%
    if pd.notna(max_age_gender) and max_age_gender > 70.0:
        return ('I', '특정세대전문형', '특정 성별/연령대 고객 비중이 70% 이상인 매장')
    return ('Unknown', '분류되지 않음', '해당 기준에 명확히 부합하지 않는 매장')


def derive_feature_list(metrics: Dict[str, float], benchmarks: Dict[str, float]) -> List[str]:
    """Generate a list of human‑readable feature descriptors based on metrics.

    This list is stored internally and later used to guide marketing strategy
    suggestions.

    Args:
        metrics: aggregated store metrics
        benchmarks: median benchmarks across all stores
    Returns:
        list of strings describing notable characteristics of the store
    """
    features: List[str] = []
    # Compare to median benchmarks where available
    delivery = metrics.get('delivery_ratio')
    if pd.notna(delivery):
        if pd.notna(benchmarks.get('delivery_median')) and delivery > benchmarks['delivery_median']:
            features.append('배달 매출 비중이 전체 중위수보다 높음')
        else:
            features.append('배달 매출 비중이 전체 중위수보다 낮음')
    reu = metrics.get('revisit_ratio')
    if pd.notna(reu):
        if pd.notna(benchmarks.get('revisit_median')) and reu > benchmarks['revisit_median']:
            features.append('재방문률이 전체 중위수보다 높음')
        else:
            features.append('재방문률이 전체 중위수보다 낮음')
    new = metrics.get('new_ratio')
    if pd.notna(new):
        if pd.notna(benchmarks.get('new_median')) and new > benchmarks['new_median']:
            features.append('신규 고객 비율이 전체 중위수보다 높음')
        else:
            features.append('신규 고객 비율이 전체 중위수보다 낮음')
    # Lifestyle segments
    flp = metrics.get('rc_flp')
    rsd = metrics.get('rc_rsd')
    wp = metrics.get('rc_wp')
    if pd.notna(flp) and pd.notna(rsd) and pd.notna(wp):
        max_seg = max(('유동', flp), ('거주', rsd), ('직장', wp), key=lambda x: x[1])[0]
        features.append(f"생활권 구성에서 '{max_seg}' 고객 비중이 가장 높음")
    # Gender / age skew
    female_young = metrics.get('female_young')
    male_senior = metrics.get('male_senior')
    female_senior = metrics.get('female_senior')
    if pd.notna(female_young) and female_young > 50.0:
        features.append('20~30대 여성 고객 비중이 매우 높음')
    if pd.notna(male_senior) and male_senior > 60.0:
        features.append('50대 이상 남성 고객 비중이 높음')
    if pd.notna(female_senior) and female_senior > 60.0:
        features.append('50대 이상 여성 고객 비중이 높음')
    # Revisit trend
    revisit_trend = metrics.get('revisit_trend')
    if pd.notna(revisit_trend):
        if revisit_trend > 0:
            features.append('재방문률이 최근 증가 추세')
        elif revisit_trend < 0:
            features.append('재방문률이 최근 감소 추세')
    # Sales trend
    sales_trend = metrics.get('sales_trend')
    if pd.notna(sales_trend):
        if sales_trend > 0:
            features.append('최근 매출 추세가 증가하는 편')
        elif sales_trend < 0:
            features.append('최근 매출 추세가 감소하는 편')
    # Long operation
    ope_cat_mean = metrics.get('ope_cat_mean')
    if pd.notna(ope_cat_mean) and ope_cat_mean >= 5.5:
        features.append('오래 운영된 매장(운영 구간 상위 10%)')
    # Single demographic skew
    max_age_gender = metrics.get('max_age_gender_ratio')
    if pd.notna(max_age_gender) and max_age_gender > 70.0:
        features.append('특정 성별/연령대 고객 비중이 매우 높음')
    return features


def build_report_prompt(store_name: str, store_region: str, archetype_code: str, archetype_name: str,
                        metrics: Dict[str, float], benchmarks: Dict[str, float]) -> str:
    """Construct a prompt for the LLM to generate an analysis report.

    Args:
        store_name: masked store name
        store_region: administrative region of the store
        archetype_code: archetype letter code (A, B, ...)
        archetype_name: archetype Korean name
        metrics: aggregated metrics for the store
        benchmarks: median benchmarks for comparison
    Returns:
        Prompt string
    """
    def pct(x):
        # The dataset provides percentage values directly (0–100).  Do not multiply again.
        return f"{x:.1f}%" if pd.notna(x) else "데이터 없음"

    prompt = (
        f"당신은 AI 비밀상담사입니다. 아래 가맹점 데이터를 바탕으로 분석 보고서를 한국어로 작성해 주세요.\n"
        f"매장명: {store_name}\n"
        f"지역: {store_region}\n"
        f"아키타입 분류: {archetype_name} ({archetype_code})\n"
        f"주요 지표와 전체 중위수 비교:\n"
        f"- 배달 매출 비중: {pct(metrics.get('delivery_ratio'))} (중위수 {pct(benchmarks.get('delivery_median'))})\n"
        f"- 재방문률: {pct(metrics.get('revisit_ratio'))} (중위수 {pct(benchmarks.get('revisit_median'))})\n"
        f"- 신규 고객 비율: {pct(metrics.get('new_ratio'))} (중위수 {pct(benchmarks.get('new_median'))})\n"
        f"- 거주/직장/유동 고객 비율: {pct(metrics.get('rc_rsd'))} / {pct(metrics.get('rc_wp'))} / {pct(metrics.get('rc_flp'))}\n"
        f"- 20~30대 여성 비율: {pct(metrics.get('female_young'))}\n"
        f"- 50대 이상 남성 비율: {pct(metrics.get('male_senior'))}\n"
        f"\n"
        f"보고서는 다음 형식으로 작성하십시오:\n"
        f"전반적인 개요를 한 단락으로 설명한 후, 아래와 같은 번호 붙은 항목으로 매장의 특징과 문제를 요약하세요.\n"
        f"1. [특징 또는 문제 1 제목]: 설명\n"
        f"2. [특징 또는 문제 2 제목]: 설명\n"
        f"3. [특징 또는 문제 3 제목]: 설명 (필요하면)\n"
        f"각 번호는 매장의 특성이나 개선이 필요한 부분을 구체적으로 다루어야 합니다.\n"
    )
    return prompt


def build_general_response_prompt(store_name: str, archetype_name: str, archetype_code: str,
                                  metrics: Dict[str, float], features: List[str], user_input: str) -> str:
    """Construct a prompt for answering general user questions about the store.

    The prompt provides the AI with the store's archetype and salient features so
    it can answer in context.
    """
    feature_text = "; ".join(features) if features else "특징 정보 없음"
    prompt = (
        f"당신은 AI 비밀상담사입니다. 현재 대화하는 매장은 '{store_name}'으로, 아키타입은 '{archetype_name} ({archetype_code})' 입니다.\n"
        f"매장의 핵심 특징: {feature_text}.\n"
        f"사용자의 질문에 친절하게 답변하세요. 데이터와 분석에 기반한 구체적인 근거를 들어 설명하고, 필요하다면 추가로 고려해야 할 사항을 안내하세요.\n"
        f"사용자 질문: {user_input}\n"
    )
    return prompt


def build_detailed_plan_prompt(store_name: str, archetype_name: str, archetype_code: str,
                               selected_strategy: str, features: List[str]) -> str:
    """Construct a prompt to generate a detailed marketing plan for the selected focus.

    Args:
        store_name: masked store name
        archetype_name: archetype Korean name
        archetype_code: letter code
        selected_strategy: one of 'sns', 'loyalty', 'community', 'growth'
        features: list of salient store features
    Returns:
        prompt for the LLM
    """
    strategy_descriptions = {
        'sns': 'SNS 홍보 (Instagram, TikTok 등)를 통해 고객 유입과 브랜드 인지도를 높이는 전략',
        'loyalty': '재방문을 유도하기 위한 로열티 프로그램, 스탬프/포인트 적립, 리타겟팅 메시지 발송 전략',
        'community': '지역 커뮤니티 및 오프라인 이벤트를 활용하여 거주 고객과 관계를 구축하는 전략',
        'growth': '신제품 출시, 세트메뉴 구성, 검색 광고 등 새로운 고객을 유입하고 브랜드를 성장시키는 전략'
    }
    feature_text = "; ".join(features) if features else "특징 정보 없음"
    prompt = (
        f"당신은 AI 마케팅 전문가입니다. 매장명은 '{store_name}'이며 아키타입은 '{archetype_name} ({archetype_code})' 입니다.\n"
        f"매장의 핵심 특징: {feature_text}.\n"
        f"선택된 마케팅 포커스: {strategy_descriptions.get(selected_strategy, selected_strategy)}.\n"
        f"매장 특성과 선택된 포커스를 고려하여 3~5개의 구체적인 실행 계획을 불릿 포인트로 작성하세요. 각 항목에는 왜 그것이 이 매장에 적합한지 간단한 이유를 함께 설명하세요.\n"
        f"또한, SNS 전략을 선택한 경우에는 인스타그램이나 틱톡에 사용할 수 있는 게시글 예시(짧은 2~3줄)를 포함하세요. 커뮤니티 전략을 선택한 경우에는 지역 커뮤니티에 올릴 글의 제목과 주요 내용을 포함하세요.\n"
    )
    return prompt


def call_openai_chat(prompt: str, model: str = 'gemini-2.5-flash') -> str:
    """Call the Google Gemini API using the provided prompt.

    The function looks for an API key in the GEMINI_API_KEY environment
    variable or in Streamlit secrets.  If no key is found, a message is
    returned instructing the user to set the key.
    """
    api_key = os.getenv('GEMINI_API_KEY') or st.secrets.get('GEMINI_API_KEY') if hasattr(st, 'secrets') else None
    if not api_key:
        return 'Google Gemini API 키가 설정되어 있지 않습니다. secrets.toml 또는 환경변수에 GEMINI_API_KEY를 설정하세요.'
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    headers = {
        'Content-Type': 'application/json'
    }
    payload = {
        'system_instruction': {
            'role': 'system',
            'parts': [{'text': '당신은 친절하고 전문적인 한국어 AI 비밀상담사입니다.'}]
        },
        'contents': [
            {
                'role': 'user',
                'parts': [{'text': prompt}]
            }
        ],
        'generationConfig': {
            'maxOutputTokens': 800,
            'temperature': 0.7
        }
    }
    try:
        response = requests.post(url, headers=headers, params={'key': api_key}, json=payload, timeout=30)
        if response.status_code != 200:
            return f"Google Gemini API 호출 실패: {response.status_code} {response.text}"
        data = response.json()
        candidates = data.get('candidates', [])
        if not candidates:
            return 'Google Gemini API 응답에 생성된 내용이 없습니다.'
        parts = candidates[0].get('content', {}).get('parts', [])
        for part in parts:
            if 'text' in part:
                return part['text'].strip()
        return 'Google Gemini API 응답에서 텍스트를 찾을 수 없습니다.'
    except Exception as e:
        return f"Google Gemini API 호출 중 오류: {e}"


def main():
    # Configure the page
    st.set_page_config(page_title='AI 비밀상담사', page_icon='🤖')

    # Load data and benchmarks once
    master_df, ops_df, cust_df = load_datasets()
    benchmarks = compute_benchmarks(ops_df, cust_df)

    # Sidebar: store search and selection
    st.sidebar.header('점포 선택')
    query = st.sidebar.text_input('점포명 검색(부분일치)')
    selected_store = None
    if query:
        # Case‑insensitive search on store name, limited to 20 matches for performance
        candidates = master_df[master_df['MCT_NM'].str.contains(query, case=False, na=False)].head(20)
        store_options = {f"{row['MCT_NM']}": row['ENCODED_MCT'] for _, row in candidates.iterrows()}
        if store_options:
            option = st.sidebar.selectbox('점포 선택', list(store_options.keys()))
            if option:
                selected_store = store_options[option]
    else:
        st.sidebar.write('검색어를 입력하세요.')

    # API key status
    api_present = bool(os.getenv('GEMINI_API_KEY') or (hasattr(st, 'secrets') and 'GEMINI_API_KEY' in st.secrets))
    api_message = '✅ Google Gemini API 키: 감지됨' if api_present else '🔒 Google Gemini API 키: 감지되지 않음'
    st.sidebar.write(api_message)

    # Main title and description
    st.title('AI 비밀상담사 - 점포 분석 & 전략 어시스턴트')
    st.markdown(
        '<p style="color: gray; font-size: 0.9rem;">점포를 선택한 뒤 ‘점포 분석’을 누르면 개요/분류 보고서를 먼저 제공합니다.\n'
        '이후 질의응답과 전략 설계를 진행할 수 있습니다.</p>',
        unsafe_allow_html=True
    )

    # Initialize session state variables if not present
    for key, default in [
        ('analysis_done', False),
        ('analysis_report', None),
        ('archetype_code', None),
        ('archetype_name', None),
        ('features', None),
        ('store_name', None),
        ('store_region', None),
        ('store_metrics', None),
        ('pending_strategy', False),
        ('selected_strategy', None),
        ('strategy_response', None),
        ('user_initial_query', None)
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # If a store has been selected, display sections
    if selected_store:
        store_row = master_df[master_df['ENCODED_MCT'] == selected_store].iloc[0]
        store_name = store_row['MCT_NM']
        store_region = store_row.get('MCT_SIGUNGU_NM', '')
        st.sidebar.success(f'선택된 가맹점: {store_name}')

        # Calculate aggregated metrics for the selected store
        metrics = aggregate_store_metrics(selected_store, ops_df, cust_df)

        # Display summary metrics for quick reference
        summary_labels = [
            '배달 매출 비중', '재방문률', '신규 고객 비율',
            '거주 고객 비중', '직장 고객 비중', '유동 고객 비중',
            '20~30대 여성 비율', '50대 이상 남성 비율'
        ]
        summary_values = [
            metrics.get('delivery_ratio'),
            metrics.get('revisit_ratio'),
            metrics.get('new_ratio'),
            metrics.get('rc_rsd'),
            metrics.get('rc_wp'),
            metrics.get('rc_flp'),
            metrics.get('female_young'),
            metrics.get('male_senior')
        ]
        benchmark_values = [
            benchmarks.get('delivery_median'),
            benchmarks.get('revisit_median'),
            benchmarks.get('new_median'),
            None, None, None, None, None
        ]
        summary_display = {
            '지표': summary_labels,
            '점포 평균값': [f"{v:.1f}%" if pd.notna(v) else '-' for v in summary_values],
            '전체 중위수': [f"{v:.1f}%" if v is not None and pd.notna(v) else '-' for v in benchmark_values]
        }
        summary_df = pd.DataFrame(summary_display)
        with st.expander('요약 지표 보기'):
            st.dataframe(summary_df, hide_index=True)

        # Section 1: Store analysis
        st.header('1) 점포 분석')
        st.write('점포를 선택한 후 ‘점포 분석’ 버튼을 눌러 현재 매장의 특징과 문제점을 담은 보고서를 생성합니다.')
        if not st.session_state['analysis_done']:
            if st.button('점포 분석'):
                # Perform classification and generate report
                code, name, desc = classify_archetype(metrics)
                features = derive_feature_list(metrics, benchmarks)
                report_prompt = build_report_prompt(store_name, store_region, code, name, metrics, benchmarks)
                report_text = call_openai_chat(report_prompt)
                # Store results in session state
                st.session_state['analysis_report'] = report_text
                st.session_state['analysis_done'] = True
                st.session_state['archetype_code'] = code
                st.session_state['archetype_name'] = name
                st.session_state['features'] = features
                st.session_state['store_name'] = store_name
                st.session_state['store_region'] = store_region
                st.session_state['store_metrics'] = metrics
                # Reset any previous strategy state
                st.session_state['pending_strategy'] = False
                st.session_state['selected_strategy'] = None
                st.session_state['strategy_response'] = None
        else:
            # Display the generated analysis report
            st.subheader('점포 분석 보고서')
            st.write(st.session_state.get('analysis_report', '보고서가 없습니다.'))

        # Section 2: Q&A and strategy design (only after analysis)
        if st.session_state['analysis_done']:
            st.header('2) 질의응답 & 전략 설계')
            # Text area for user questions
            user_query = st.text_area('질문을 입력하세요 (예: 우리 가게는 어떤 채널이 좋아?)', '')
            # Two buttons: ask question or request marketing suggestions
            col1, col2 = st.columns([1, 1])
            ask_clicked = col1.button('질문하기')
            propose_clicked = col2.button('마케팅 전략 제안 받기')

            # Handle generic questions
            if ask_clicked and user_query:
                query_lower = user_query.lower()
                # if marketing keywords appear, treat as strategy request
                marketing_keywords = ['마케팅', '전략', '홍보', '프로모션', '쿠폰', '재방문', '리타겟팅']
                is_marketing = any(kw in query_lower for kw in marketing_keywords)
                if is_marketing:
                    st.session_state['pending_strategy'] = True
                    st.session_state['user_initial_query'] = user_query
                else:
                    response_prompt = build_general_response_prompt(
                        store_name=st.session_state['store_name'],
                        archetype_name=st.session_state['archetype_name'],
                        archetype_code=st.session_state['archetype_code'],
                        metrics=st.session_state['store_metrics'],
                        features=st.session_state['features'],
                        user_input=user_query
                    )
                    answer = call_openai_chat(response_prompt)
                    st.write(answer)

            # Handle explicit marketing suggestion request
            if propose_clicked and not st.session_state.get('pending_strategy'):
                st.session_state['pending_strategy'] = True
                st.session_state['user_initial_query'] = user_query or ''

            # If strategy request is pending, show strategy options
            if st.session_state.get('pending_strategy'):
                st.info('마케팅 전략 요청을 감지했습니다. 아래 중 집중하고 싶은 영역을 선택하세요.')
                strategies = {
                    'sns': 'SNS 홍보 (Instagram/TikTok 등)',
                    'loyalty': '재방문 유도/로열티 프로그램',
                    'community': '지역 커뮤니티/오프라인 이벤트',
                    'growth': '신규 고객 유입/브랜드 성장'
                }
                selected_key = st.radio('마케팅 전략 선택', list(strategies.keys()), format_func=lambda x: strategies[x], key='strategy_radio')
                if st.button('선택한 전략에 대한 세부 계획 요청'):
                    st.session_state['selected_strategy'] = selected_key
                    plan_prompt = build_detailed_plan_prompt(
                        store_name=st.session_state['store_name'],
                        archetype_name=st.session_state['archetype_name'],
                        archetype_code=st.session_state['archetype_code'],
                        selected_strategy=selected_key,
                        features=st.session_state['features']
                    )
                    plan_response = call_openai_chat(plan_prompt)
                    st.session_state['strategy_response'] = plan_response
                    st.session_state['pending_strategy'] = False

            # Display detailed strategy plan if available
            if st.session_state.get('strategy_response'):
                st.subheader('선택한 전략에 대한 세부 계획')
                st.write(st.session_state['strategy_response'])


if __name__ == '__main__':
    main()