import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Data Loading and Merging ---

def load_and_merge_data(fear_greed_file, historical_file):
    fng_df = pd.read_csv(fear_greed_file)
    
    fng_df['Date'] = pd.to_datetime(fng_df['date']).dt.normalize() 
    fng_df = fng_df[['Date', 'classification']] 
    fng_df.rename(columns={'classification': 'Sentiment_Classification'}, inplace=True)

    hist_df = pd.read_csv(historical_file)
    hist_df['Date'] = pd.to_datetime(hist_df['Timestamp IST'], dayfirst=True, errors='coerce').dt.normalize()
    hist_df.dropna(subset=['Date'], inplace=True) 

    merged_df = pd.merge(hist_df, fng_df, on='Date', how='left')

    return merged_df

# --- 2. Data Cleaning and Preprocessing ---

def preprocess_data(df):
    df_trades = df[df['Closed PnL'] != 0].copy()
    df_trades['Closed PnL'] = pd.to_numeric(df_trades['Closed PnL'], errors='coerce')
    
    df_trades.dropna(subset=['Closed PnL', 'Sentiment_Classification'], inplace=True)

    df_trades['Win'] = df_trades['Closed PnL'] > 0

    return df_trades


def perform_cohort_analysis(df_trades):
    cohort_analysis = df_trades.groupby('Sentiment_Classification').agg(
        Total_Trades=('Closed PnL', 'count'),
        Average_PnL=('Closed PnL', 'mean'),
        Median_PnL=('Closed PnL', 'median'),
        Win_Rate=('Win', 'mean')
    ).reset_index()

    cohort_analysis['Win_Rate'] = (cohort_analysis['Win_Rate'] * 100).round(2)
    cohort_analysis.rename(columns={'Win_Rate': 'Win_Rate (%)'}, inplace=True)
    cohort_analysis.sort_values(by='Total_Trades', ascending=False, inplace=True)
    cohort_analysis['Average_PnL'] = cohort_analysis['Average_PnL'].map('${:,.2f}'.format)
    cohort_analysis['Median_PnL'] = cohort_analysis['Median_PnL'].map('${:,.2f}'.format)


    print("\n--- Sentiment Cohort Performance Analysis ---", flush=True)
    print(cohort_analysis.to_markdown(index=False), flush=True)

    return cohort_analysis


def backtest_strategy(df_trades):
    contrarian_trades = df_trades[
        ((df_trades['Sentiment_Classification'] == 'Extreme Fear') & (df_trades['Side'] == 'BUY')) |
        ((df_trades['Sentiment_Classification'] == 'Extreme Greed') & (df_trades['Side'] == 'SELL'))
    ].copy()

    strategy_cumulative_pnl = contrarian_trades['Closed PnL'].cumsum()

    total_pnl = strategy_cumulative_pnl.iloc[-1] if not strategy_cumulative_pnl.empty else 0
    trade_count = len(contrarian_trades)
    win_rate = (contrarian_trades['Win'].sum() / trade_count) * 100 if trade_count > 0 else 0

    print("\n--- Contrarian Sentiment Strategy Backtest ---", flush=True)
    print(f"Strategy Trades Count: {trade_count}", flush=True)
    print(f"Total Closed PnL: ${total_pnl:,.2f}", flush=True)
    print(f"Win Rate: {win_rate:.2f}%", flush=True)

    # Plot cumulative PnL
    if not strategy_cumulative_pnl.empty:
        plt.figure(figsize=(10, 6))
        strategy_cumulative_pnl.plot()
        plt.title('Cumulative PnL for Contrarian Sentiment Strategy')
        plt.xlabel('Trade Index')
        plt.ylabel('Cumulative PnL (USD)')
        plt.grid(True)
        plt.savefig('contrarian_strategy_pnl.png')
        plt.close()
        print("Generated plot: contrarian_strategy_pnl.png", flush=True)

if __name__ == "__main__":
    merged_df = load_and_merge_data('fear_greed_index.csv', 'historical_data.csv')
    df_trades = preprocess_data(merged_df)
    
    cohort_analysis_results = perform_cohort_analysis(df_trades)
    backtest_strategy(df_trades)