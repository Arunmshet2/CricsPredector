import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor, XGBClassifier
from sklearn.linear_model import LogisticRegression
import joblib

def train_models():
    print("Loading data...")
    if not os.path.exists('data_pipeline/synthetic_matches.csv'):
        print("Data not found. Run generate_data.py first.")
        return None
        
    df = pd.read_csv('data_pipeline/synthetic_matches.csv')
    
    # Feature Engineering
    df['balls_left'] = 120 - (df['overs'].apply(np.floor) * 6 + (df['overs'] % 1) * 10)
    df['wickets_left'] = 10 - df['wickets']
    df['crr'] = df['current_score'] / df['overs']
    
    # --- 1. Score Predictor ---
    print("Training Score Predictor model...")
    X_score = df[['batting_team', 'bowling_team', 'venue', 'current_score', 'balls_left', 'wickets_left', 'crr', 'runs_last_5']]
    y_score = df['final_score']
    
    categorical_features = ['batting_team', 'bowling_team', 'venue']
    numeric_features = ['current_score', 'balls_left', 'wickets_left', 'crr', 'runs_last_5']
    
    preprocessor_score = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
        ]
    )
    
    score_model = Pipeline(steps=[
        ('preprocessor', preprocessor_score),
        ('regressor', XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42))
    ])
    
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_score, y_score, test_size=0.2, random_state=42)
    score_model.fit(X_train_s, y_train_s)
    print(f"Score Predictor R2: {score_model.score(X_test_s, y_test_s):.4f}")
    
    os.makedirs('data_pipeline/models', exist_ok=True)
    joblib.dump(score_model, 'data_pipeline/models/score_predictor.pkl')
    
    # --- 2. Win Probability Predictor ---
    # Win predictor should take context + 'target' instead of predicting based on 'final_score'
    print("Training Win Probability model...")
    # Add target feature
    df['target'] = df['final_score'] + 1
    
    X_win = df[['batting_team', 'bowling_team', 'venue', 'target', 'current_score', 'balls_left', 'wickets_left', 'crr']]
    y_win = df['is_win']
    
    numeric_features_win = ['target', 'current_score', 'balls_left', 'wickets_left', 'crr']
    preprocessor_win = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features_win),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
        ]
    )
    
    win_model = Pipeline(steps=[
        ('preprocessor', preprocessor_win),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000)) 
    ])
    
    X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(X_win, y_win, test_size=0.2, random_state=42)
    win_model.fit(X_train_w, y_train_w)
    print(f"Win Predictor Accuracy: {win_model.score(X_test_w, y_test_w):.4f}")
    
    joblib.dump(win_model, 'data_pipeline/models/win_predictor.pkl')
    print("Models saved in data_pipeline/models/")
    
    return df

def generate_visualizations(df):
    print("Generating visualizations...")
    os.makedirs('cricket_predictor/predictor_app/static/images', exist_ok=True)
    
    # Average Score by Team
    plt.figure(figsize=(12, 6))
    avg_scores = df.groupby('batting_team')['final_score'].mean().sort_values(ascending=False)
    sns.barplot(x=avg_scores.values, y=avg_scores.index, palette='viridis')
    plt.title('Average First Innings Score by Team', fontsize=16)
    plt.xlabel('Average Score', fontsize=12)
    plt.ylabel('Team', fontsize=12)
    plt.tight_layout()
    plt.savefig('cricket_predictor/predictor_app/static/images/avg_scores.png')
    plt.close()
    
    # Win Rate by Team
    plt.figure(figsize=(12, 6))
    win_rates = df.groupby('batting_team')['is_win'].mean().sort_values(ascending=False) * 100
    sns.barplot(x=win_rates.values, y=win_rates.index, palette='mako')
    plt.title('Win Percentage When Batting First', fontsize=16)
    plt.xlabel('Win %', fontsize=12)
    plt.ylabel('Team', fontsize=12)
    plt.tight_layout()
    plt.savefig('cricket_predictor/predictor_app/static/images/win_rates.png')
    plt.close()
    
    print("Visualizations saved.")

if __name__ == '__main__':
    df = train_models()
    if df is not None:
        generate_visualizations(df)
