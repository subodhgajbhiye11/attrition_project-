# Employee attrition prediction with fairness audit

Run:

    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000

- Backend: Flask and logistic regression (`app.py`)
- Dashboard: `static/index.html`, refreshes every 3 seconds
- Data: synthetic. The "live" feed is a simulator, kept in memory.
- Fairness: flag rate, leavers caught and false alarms by gender and age group. A flag-rate ratio below 0.80 is a prompt to investigate, not proof of bias; passing does not prove fairness.
- Gender and age are not model inputs, but other features can act as proxies for them.
- Before real use: connect a real data source, add login, get consent and legal review, and never let the score alone decide anything about a person.
