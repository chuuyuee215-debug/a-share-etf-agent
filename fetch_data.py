import base64
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

# 1. 设定 ETF 标的池（代码: 名称）
ETF_POOL = {
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
    "588000": "科创50ETF",
    "512890": "红利低波ETF",
    "518880": "黄金ETF",
    "513100": "纳指ETF",
}

START_DATE = "20200101"
END_DATE = "20261124"
DATA_DIR = "data"


def fetch_single_etf(
    code: str,
    name: str,
    start_date: str,
    end_date: str,
    max_retries: int = 3,
    base_sleep: float = 3.0,
) -> pd.DataFrame:
    """拉取单只 ETF 历史日线并做基础清洗（带指数退避重试，缓解东财偶发限流/断连）"""
    df = None
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            df = ak.fund_etf_hist_em(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
            )
            if df is not None and not df.empty:
                break
            last_err = ValueError(f"{code} ({name}) 返回空数据")
        except Exception as e:
            last_err = e

        if attempt < max_retries:
            time.sleep(base_sleep * (2 ** (attempt - 1)))

    if df is None or df.empty:
        raise ValueError(f"{code} ({name}) 拉取失败（已重试 {max_retries} 次）: {last_err}")

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
    }
    df = df.rename(columns=rename_map)

    keep_cols = [c for c in ["date", "open", "high", "low", "close", "volume", "amount"] if c in df.columns]
    df = df[keep_cols].copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["close"])

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"]).reset_index(drop=True)
    return df
def sync_file_to_github(local_path: Path, repo_path: str) -> tuple[bool, str]:
    """将更新后的 CSV 同步回 GitHub 仓库（未配置 Secrets 时自动跳过）"""
    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPO")  # 格式：用户名/仓库名
    branch = os.getenv("GITHUB_BRANCH", "main")
    if not token or not repo:
        return False, "未配置 GITHUB_TOKEN/GITHUB_REPO，仅更新本地"

    url = f"https://api.github.com/repos/{repo}/contents/{repo_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "etf-agent-updater",
    }

    sha = None
    try:
        req = urllib.request.Request(f"{url}?ref={branch}", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except Exception:
        sha = None

    content_b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
    payload = {
        "message": f"chore(data): update {repo_path}",
        "content": content_b64,
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    put_req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={**headers, "Content-Type": "application/json"},
        method="PUT",
    )
    try:
        with urllib.request.urlopen(put_req, timeout=20) as resp:
            if resp.status in (200, 201):
                return True, f"已同步至 GitHub ({branch})"
            return False, f"GitHub 同步失败（状态码 {resp.status}）"
    except Exception as e:
        return False, f"GitHub 同步异常：{e}"


def update_etf_data_incremental(
    codes: list[str],
    data_dir: str = DATA_DIR,
    default_start_date: str = START_DATE,
    end_date: str | None = None,
    sleep_seconds: float = 1.5,
) -> dict[str, dict]:
    """
    增量更新本地 ETF 日线 CSV，并在配置了 GitHub Secrets 时同步回仓库。
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    report: dict[str, dict] = {}

    for idx, code in enumerate(codes):
        etf_name = ETF_POOL.get(code, code)
        csv_path = out_dir / f"{code}.csv"
        old_df = None
        start_dt_str = default_start_date

        if csv_path.exists():
            try:
                old_df = pd.read_csv(csv_path)
                if not old_df.empty and "date" in old_df.columns:
                    max_dt = pd.to_datetime(old_df["date"]).max()
                    next_start = max_dt - timedelta(days=3)
                    start_dt_str = next_start.strftime("%Y%m%d")
            except Exception as e:
                report[code] = {"status": "error", "msg": f"读取旧文件失败: {e}"}
                continue

        if start_dt_str > end_date:
            report[code] = {
                "status": "up_to_date",
                "msg": f"已是最新（截至 {end_date}）",
                "rows": 0 if old_df is None else len(old_df),
            }
            continue

        try:
            new_df = fetch_single_etf(
                code=code,
                name=etf_name,
                start_date=start_dt_str,
                end_date=end_date,
            )

            if new_df is None or new_df.empty:
                report[code] = {
                    "status": "no_new_data",
                    "msg": f"{start_dt_str}~{end_date} 无新增交易日数据",
                    "rows": 0 if old_df is None else len(old_df),
                }
            else:
                if old_df is not None and not old_df.empty:
                    old_df["date"] = pd.to_datetime(old_df["date"]).dt.strftime("%Y-%m-%d")
                    new_df["date"] = pd.to_datetime(new_df["date"]).dt.strftime("%Y-%m-%d")
                    combined = pd.concat([old_df, new_df], ignore_index=True)
                else:
                    combined = new_df.copy()
                    combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")

                combined = (
                    combined.drop_duplicates(subset=["date"], keep="last")
                    .sort_values("date")
                    .reset_index(drop=True)
                )
                combined.to_csv(csv_path, index=False, encoding="utf-8-sig")

                _, sync_msg = sync_file_to_github(
                    local_path=csv_path,
                    repo_path=f"{out_dir.as_posix()}/{code}.csv",
                )

                report[code] = {
                    "status": "ok",
                    "msg": f"已更新至 {combined['date'].iloc[-1]}（共 {len(combined)} 行）｜{sync_msg}",
                    "rows": len(combined),
                }
        except Exception as e:
            report[code] = {"status": "error", "msg": str(e)}

        if idx < len(codes) - 1:
            time.sleep(sleep_seconds)

    return report


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"开始拉取 ETF 数据（区间: {START_DATE} ~ {END_DATE}）...\n")

    for code, name in ETF_POOL.items():
        try:
            df = fetch_single_etf(code, name, START_DATE, END_DATE)
            out_path = os.path.join(DATA_DIR, f"{code}.csv")
            df.to_csv(out_path, index=False, encoding="utf-8-sig")

            min_d = df["date"].min().strftime("%Y-%m-%d")
            max_d = df["date"].max().strftime("%Y-%m-%d")
            print(f"[成功] {code} {name} | 行数: {len(df)} | 区间: {min_d} ~ {max_d} | 已保存至 {out_path}")
        except Exception as e:
            print(f"[失败] {code} {name} | 原因: {e}")

        time.sleep(0.5)

    print("\n数据拉取任务结束！")


if __name__ == "__main__":
    main()