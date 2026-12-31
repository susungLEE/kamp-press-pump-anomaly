"""
B3팀 공용 기준 (Segment 생성 + 특징 계산)
- 모든 팀원이 이 파일의 함수만 사용한다. 직접 다시 짜지 않는다.
- 결과는 split.csv 의 segment_id / start 와 1:1로 일치해야 한다.

[기준 요약]
1. 원본 CSV의 TimeStamp(밀리초 포함)를 그대로 pd.to_datetime 으로 변환한다.
   엑셀로 열었다 저장한 파일(00:00.1 형식)은 쓰지 않는다.
2. 모든 열이 같은 완전 중복 행은 첫 행만 남긴다 (정상 1행 삭제).
3. 앞 행과 간격이 0.11초를 넘으면 새 Segment. 10행 미만 Segment는 제외.
4. 표준편차: 모표준편차 (ddof=0, numpy 기본값)
   첨도: Pearson 첨도, 표본 보정 없음 (scipy kurtosis(fisher=False, bias=True)), 정규분포 = 3
   → "이 Segment 자체의 모양"을 기술하는 값으로 통일한다.
"""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

GAP = 0.11
MIN_LEN = 10
SENSORS = {'AI0': 'AI0_Vibration', 'AI1': 'AI1_Vibration', 'AI2': 'AI2_Current'}


def load_segments(path, prefix):
    """원본 CSV → 10행 이상 Segment 목록 [(segment_id, DataFrame), ...]
    prefix: 정상 'N', 이상 'A'"""
    d = pd.read_csv(path, index_col=0)
    d = d.drop_duplicates().reset_index(drop=True)
    d['t'] = pd.to_datetime(d['TimeStamp'])
    d['seg'] = (d['t'].diff().dt.total_seconds() > GAP).cumsum()
    out = []
    for seg_no, g in d.groupby('seg'):
        if len(g) < MIN_LEN:
            continue
        # 번호는 짧은 Segment까지 포함한 원래 순번 (split.csv 와 동일, 예: N0437, A0003)
        out.append((f'{prefix}{seg_no:04d}', g))
    return out


def features22(g):
    """Segment 하나 → 특징 22개 (dict)"""
    f = {}
    for k, col in SENSORS.items():
        x = g[col].to_numpy(dtype=float)
        f[f'{k}_mean'] = x.mean()
        f[f'{k}_rms'] = np.sqrt(np.mean(x ** 2))
        f[f'{k}_std'] = x.std(ddof=0)
        f[f'{k}_max'] = x.max()
        f[f'{k}_min'] = x.min()
        f[f'{k}_p2p'] = x.max() - x.min()
        f[f'{k}_kurt'] = kurtosis(x, fisher=False, bias=True)
    a0 = g['AI0_Vibration'].to_numpy(dtype=float)
    a1 = g['AI1_Vibration'].to_numpy(dtype=float)
    f['AI0_AI1_corr'] = np.corrcoef(a0, a1)[0, 1] if a0.std() > 0 and a1.std() > 0 else 0.0
    return f


# 최종 채택 특징 (B 조합, 8개)
FEATURES_B = ['AI0_rms', 'AI0_p2p', 'AI0_kurt', 'AI1_rms', 'AI1_p2p', 'AI1_kurt',
              'AI0_AI1_corr', 'AI2_kurt']


def build_table(normal_csv='press_data_normal.csv', outlier_csv='outlier_data.csv',
                split_csv='split.csv'):
    """특징표 + split.csv 의 part/label 을 붙인 표 반환 (547행)"""
    rows = []
    for prefix, path in [('N', normal_csv), ('A', outlier_csv)]:
        for sid, g in load_segments(path, prefix):
            r = {'segment_id': sid, 'n': len(g), 'start': g['TimeStamp'].iloc[0]}
            r.update(features22(g))
            rows.append(r)
    tab = pd.DataFrame(rows)
    sp = pd.read_csv(split_csv)
    tab = tab.merge(sp[['segment_id', 'label', 'part', 'start']], on=['segment_id', 'start'],
                    how='left', validate='1:1')
    assert tab['part'].notna().all(), 'split.csv 와 Segment가 일치하지 않음'
    return tab


if __name__ == '__main__':
    tab = build_table()
    print('Segment 수:', (tab.segment_id.str[0] == 'N').sum(), '(정상)',
          (tab.segment_id.str[0] == 'A').sum(), '(이상)')
    print(pd.crosstab(tab.part, tab.label))
