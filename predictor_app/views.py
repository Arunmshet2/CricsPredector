from django.shortcuts import render
from .ml_inference import run_predictions

TEAMS = [
    'Chennai Super Kings',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Delhi Capitals',
    'Sunrisers Hyderabad',
    'Rajasthan Royals',
    'Punjab Kings'
]

VENUES = [
    'M. Chinnaswamy Stadium',
    'Eden Gardens',
    'Wankhede Stadium',
    'MA Chidambaram Stadium',
    'Arun Jaitley Stadium',
    'Rajiv Gandhi International Stadium',
    'Sawai Mansingh Stadium',
    'Punjab Cricket Association Stadium'
]

def index(request):
    context = {
        'teams': TEAMS,
        'venues': VENUES
    }
    return render(request, 'index.html', context)

def predict_score(request):
    if request.method == 'POST':
        batting_team = request.POST.get('batting_team')
        bowling_team = request.POST.get('bowling_team')
        venue = request.POST.get('venue')
        current_score = int(request.POST.get('current_score', 0))
        target_score = request.POST.get('target_score', '')
        target_score = int(target_score) if target_score else None
        overs = float(request.POST.get('overs', 0))
        wickets = int(request.POST.get('wickets', 0))
        runs_last_5 = int(request.POST.get('runs_last_5', 0))

        try:
            prediction_results = run_predictions(
                batting_team, bowling_team, venue, current_score, overs, wickets, runs_last_5, target_score
            )
        except Exception as e:
            prediction_results = {'error': str(e)}

        context = {
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'venue': venue,
            'current_score': current_score,
            'overs': overs,
            'wickets': wickets,
            'results': prediction_results
        }
        return render(request, 'result.html', context)
    return render(request, 'index.html')
