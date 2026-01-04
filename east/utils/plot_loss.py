import matplotlib.pyplot as plt
import pandas as pd
import os
import argparse

def smooth(values, window=10):
    return values.rolling(window, center=True).mean()


def plot_losses(csv_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    
    df = pd.read_csv(csv_path)
    
    loss_cols = ['geo_loss', 'cls_loss', 'total_loss']
    labels = ['Geo Loss', 'BCE + Dice Loss', 'Total Loss']
    
    for col, label in zip(loss_cols, labels):
        plt.figure(figsize=(10,6))
        smooth_values = smooth(df[col], window=5)
        plt.plot(df['epoch'], smooth_values, linestyle='-', marker='None')    
        plt.xticks(ticks=range(0, df['epoch'].max() + 1, 100),
                   labels=range(0, df['epoch'].max() + 1, 100))    
        plt.title(f'{label} Across Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.xticks(df['epoch'])
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, f"{col}.png")
        plt.savefig(save_path)
        plt.close()
        
    print(f"All loss plots have been saved in: {save_dir}")


def plot_trend(csv_path, save_path="assets/loss2/trend.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    df = pd.read_csv(csv_path)
    
    plt.figure(figsize=(10, 6), facecolor='white')  
    
    plt.plot(smooth(df['geo_loss'], 7),   label='Geo Loss',   linewidth=3.8, color='#1f77b4')
    plt.plot(smooth(df['cls_loss'], 7),   label='Dice + BCE Loss',   linewidth=3.8, color='#ff7f0e')
    plt.plot(smooth(df['total_loss'], 7), label='Total Loss', linewidth=4.2, color='#2ca02c')

    plt.xticks([])
    plt.yticks([])
    
    for spine in plt.gca().spines.values():
        spine.set_visible(False)
    
    plt.grid(False)
    
    plt.legend(fontsize=15, frameon=False, loc='upper right')
    
    plt.gca().set_facecolor('white')
    
    plt.tight_layout(pad=0.8)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Trend plot (white background) saved: {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Plot and save separate loss graphs.")
    parser.add_argument("--csv", type=str, default="weights/loss_history_2.csv", help="Path to the CSV file containing loss data")
    parser.add_argument("--out", type=str, default="assets/loss2", help="Directory to save the plots")
    
    args = parser.parse_args()
    
    plot_losses(args.csv, args.out)
    plot_trend(args.csv)


if __name__ == "__main__":
    main()
