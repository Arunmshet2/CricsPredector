import pandas as pd
import numpy as np
import random
import os

TEAMS = [
    'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Delhi Capitals', 'Sunrisers Hyderabad',
    'Rajasthan Royals', 'Punjab Kings'
]

VENUES = [
    'M. Chinnaswamy Stadium', 'Eden Gardens', 'Wankhede Stadium',
    'MA Chidambaram Stadium', 'Arun Jaitley Stadium',
    'Rajiv Gandhi International Stadium', 'Sawai Mansingh Stadium',
    'Punjab Cricket Association Stadium'
]

def generate_matches(num_matches=3000):
    np.random.seed(42)
    random.seed(42)
    
    data = []
    
    for i in range(num_matches):
        team_a, team_b = random.sample(TEAMS, 2)
        venue = random.choice(VENUES)
        
        # Simulate innings 1 score
        base_score = 150
        if team_a in ['Chennai Super Kings', 'Mumbai Indians']:
            base_score += 15
        if team_a in ['Royal Challengers Bangalore', 'Kolkata Knight Riders']:
            base_score += 10
            
        noise = np.random.normal(0, 15)
        innings1_score = int(base_score + noise)
        innings1_score = max(80, min(250, innings1_score))
        
        # Simulate innings 2 score (Chasing)
        target = innings1_score + 1
        chasing_base = 150
        if team_b in ['Chennai Super Kings', 'Mumbai Indians']:
            chasing_base += 15
            
        chase_noise = np.random.normal(0, 15)
        innings2_score = int(chasing_base + chase_noise)
        
        # Did team A (batting first) win?
        # If innings2_score < target, team A wins.
        # But wait, maybe they got chased down.
        # Let's add some pressure factor. If target > 180, chasing is harder.
        if target > 180:
            innings2_score -= int((target - 180) * 0.5)
            
        is_win = 1 if innings2_score < target else 0
        
        # Generate some snapshots for the score predictor
        curr_overs = round(random.uniform(5.0, 19.5), 1)
        curr_overs_floor = int(curr_overs)
        balls = int((curr_overs - curr_overs_floor) * 10)
        
        # Current score should be proportional to overs, somewhat
        run_rate = innings1_score / 20.0
        current_score = int(run_rate * curr_overs + np.random.normal(0, 5))
        current_score = max(10, min(current_score, innings1_score))
        
        # Current wickets
        wickets_rate = 10 / 20.0
        current_wickets = int(wickets_rate * curr_overs + np.random.normal(0, 1.5))
        current_wickets = max(0, min(current_wickets, 9))
        
        # Runs in last 5 overs
        if curr_overs >= 5:
            last_5 = int(run_rate * 5 + np.random.normal(0, 5))
        else:
            last_5 = current_score
        last_5 = max(0, min(last_5, current_score))
        
        data.append({
            'batting_team': team_a,
            'bowling_team': team_b,
            'venue': venue,
            'current_score': current_score,
            'overs': curr_overs,
            'wickets': current_wickets,
            'runs_last_5': last_5,
            'final_score': innings1_score,
            'target': target, # <--- Added explicitly
            'is_win': is_win
        })
        
    df = pd.DataFrame(data)
    
    os.makedirs('data_pipeline', exist_ok=True)
    df.to_csv('data_pipeline/synthetic_matches.csv', index=False)
    print(f"Generated {num_matches} match snapshots in data_pipeline/synthetic_matches.csv")

if __name__ == '__main__':
    generate_matches()
