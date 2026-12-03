
import streamlit as st
import pandas as pd
import numpy as np
import json
import io
import unicodedata
from itertools import combinations

from supabase import create_client
from google import genai

from datetime import date, datetime, timedelta, timezone, time
from zoneinfo import ZoneInfo
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix


# ==========================================
# 1. PAGE SETTINGS
# ==========================================
st.set_page_config(
    page_title="AI Shift Planner",
    page_icon="📅",
    layout="wide"
)


def apply_light_theme():
    """Apply a consistent, high-contrast light interface."""
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --text-color: #172554;
            --background-color: #F3F7FF;
            --secondary-background-color: #FFFFFF;
            --primary-color: #2563EB;
        }
        html, body, [data-testid="stAppViewContainer"] {
            background: #F3F7FF !important;
            color: #172554 !important;
        }
        [data-testid="stHeader"] {
            background: rgba(243,247,255,0.96) !important;
        }
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {
            color: #163A70 !important;
        }
        [data-testid="stAppViewContainer"] h2 {
            border-bottom: 2px solid #D7E7FF;
            padding-bottom: 0.3rem;
        }
        .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2,
        .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stMetricLabel"],
        .stApp [data-testid="stMetricValue"] {
            color: #1F2937 !important;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #FFFFFF 0%, #F0F6FF 100%) !important;
            border: 1px solid #C9DDFB !important;
            padding: 16px !important;
            border-radius: 14px !important;
            box-shadow: 0 3px 12px rgba(37,99,235,0.08);
        }
        [data-testid="stTabs"] button {
            color: #334155 !important;
            font-weight: 600 !important;
            padding-top: 12px !important;
            padding-bottom: 12px !important;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #1D4ED8 !important;
            border-bottom: 3px solid #3B82F6 !important;
        }
        [data-testid="stExpander"] {
            background: #FFFFFF !important;
            border: 1px solid #C9DDFB !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 8px rgba(37,99,235,0.06);
        }
        [data-testid="stDataFrame"] {
            background: #FFFFFF !important;
            border: 1px solid #DCE3ED !important;
            border-radius: 10px !important;
            overflow: hidden !important;
        }
        /* Keep status messages readable on the light interface. */
        [data-testid="stAlert"] {
            border-radius: 10px !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] span {
            color: #1F2937 !important;
        }
        /* Streamlit's dataframe uses an embedded grid; the app theme is
           also fixed to light in .streamlit/config.toml. */
        [data-testid="stDataFrame"] canvas {
            background: #FFFFFF !important;
        }
        [data-testid="stDataFrame"] [role="grid"] {
            background: #FFFFFF !important;
            color: #1F2937 !important;
        }
        input, textarea, [data-baseweb="select"] > div {
            background: #FFFFFF !important;
            color: #1F2937 !important;
        }
        [data-testid="stButton"] button {
            border-radius: 9px !important;
            font-weight: 600 !important;
        }
        [data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(90deg, #2563EB, #0EA5E9) !important;
            color: #FFFFFF !important;
            border-color: #2563EB !important;
            box-shadow: 0 3px 10px rgba(37,99,235,0.20);
        }
        [data-testid="stButton"] button:hover {
            border-color: #0EA5E9 !important;
            color: #1D4ED8 !important;
        }
        [data-testid="stAlert"] {
            border-left-width: 6px !important;
            border-radius: 12px !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 2. SUPABASE CONNECTION
# ==========================================
@st.cache_resource
def init_supabase():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_SECRET_KEY"]
    )


try:
    supabase = init_supabase()
except Exception as e:
    st.error("Nepodařilo se připojit k databázi Supabase.")
    st.exception(e)
    st.stop()


# ==========================================
# 2.1. GEMINI AI CONNECTION
# ==========================================
GEMINI_MODEL = "gemini-3.5-flash-lite"


@st.cache_resource
def init_gemini():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)


def test_gemini_connection():
    client = init_gemini()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "Reply with exactly: "
            "AI Shift Planner connection successful."
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text


# ==========================================
# 2.1.5. CONSENT SCENARIO SWEEP
# ==========================================
def run_consent_scenario_sweep(
    active_employees,
    week_preferences,
    shift_requirements,
    branches,
    selected_week,
    long_shift_history=None,
    solver_time_limit=2.0
):
    """Test every Yes/No combination for employees whose consent is Unknown.

    This is a read-only simulation: it works on copies and never writes to Supabase.
    A solver timeout is reported as unknown, never as infeasible.
    """
    prefs = week_preferences.copy().reset_index(drop=True)
    consent = prefs["long_shift_consent"].fillna("Unknown").astype(str).str.strip()
    unknown_indices = [i for i, value in enumerate(consent) if value.lower() in ("unknown", "")]
    if not unknown_indices:
        return {
            "status": "not_needed",
            "unknown_count": 0,
            "rows": [],
            "reason": "Žádní zaměstnanci s neznámým souhlasem nebyli nalezeni."
        }
    if len(unknown_indices) > 8:
        return {
            "status": "not_run",
            "unknown_count": len(unknown_indices),
            "rows": [],
            "reason": "Pro bezpečný a časově přiměřený test je podporováno nejvýše 8 neznámých souhlasů."
        }

    history = long_shift_history
    if history is None:
        history = load_long_shift_history(selected_week)

    rows = []
    total = 2 ** len(unknown_indices)
    completed = 0
    progress = st.progress(0, text="Připravuji test kombinací souhlasů…")
    for yes_count in range(len(unknown_indices) + 1):
        for yes_indices in combinations(unknown_indices, yes_count):
            scenario_prefs = prefs.copy(deep=True)
            scenario_prefs.loc[unknown_indices, "long_shift_consent"] = "No"
            if yes_indices:
                scenario_prefs.loc[list(yes_indices), "long_shift_consent"] = "Yes"
            try:
                outcome = run_scheduling_algorithm(
                    active_employees,
                    scenario_prefs,
                    shift_requirements,
                    branches,
                    selected_week,
                    long_shift_history=history,
                    solver_time_limit=solver_time_limit
                )
                if outcome.get("feasible"):
                    result_status = "feasible"
                elif int(outcome.get("solver_status", -1)) == 2:
                    result_status = "infeasible"
                else:
                    result_status = "unknown"
                assigned = int(outcome.get("assigned_positions", 0))
                unassigned = int(outcome.get("unassigned_positions", 0))
                message = str(outcome.get("message", outcome.get("solver_message", "")))[:180]
            except Exception as exc:
                result_status = "unknown"
                assigned = 0
                unassigned = None
                message = str(exc)[:180]
            rows.append({
                "yes_count": yes_count,
                "status": result_status,
                "assigned_positions": assigned,
                "unassigned_positions": unassigned,
                "message": message
            })
            completed += 1
            progress.progress(completed / total, text=f"Ověřuji kombinaci {completed}/{total}…")
    progress.empty()

    summary = []
    for yes_count in range(len(unknown_indices) + 1):
        group = [r for r in rows if r["yes_count"] == yes_count]
        summary.append({
            "yes_count": yes_count,
            "total": len(group),
            "feasible": sum(r["status"] == "feasible" for r in group),
            "infeasible": sum(r["status"] == "infeasible" for r in group),
            "unknown": sum(r["status"] == "unknown" for r in group)
        })

    first_feasible = next((r["yes_count"] for r in summary if r["feasible"] > 0), None)
    guaranteed_from = None
    for candidate in range(len(unknown_indices) + 1):
        tail = [r for r in summary if r["yes_count"] >= candidate]
        if tail and all(r["feasible"] == r["total"] for r in tail):
            guaranteed_from = candidate
            break

    return {
        "status": "completed",
        "unknown_count": len(unknown_indices),
        "tested_combinations": len(rows),
        "summary": summary,
        "rows": rows,
        "minimum_yes_with_any_feasible": first_feasible,
        "guaranteed_yes_threshold": guaranteed_from,
        "solver_time_limit_seconds_per_combination": solver_time_limit
    }


# ==========================================
# 2.2. AI CONFLICT ANALYSIS
# ==========================================
def generate_ai_conflict_analysis(issues, selected_week, scenario_result=None):
    """
    Gemini explains validation findings and proposes manager actions.

    Only anonymized issue information is sent to Gemini.
    Employee IDs, names and personal comments are excluded.
    Gemini does not modify the database or schedule.
    """

    client = init_gemini()

    grouped_issues = {}

    for issue in issues:
        issue_type = str(issue.get("issue_type", "UNKNOWN"))
        severity = str(issue.get("severity", "Unknown"))
        description = str(issue.get("description", "No description"))
        action = str(
            issue.get("recommended_action", "No action specified")
        )

        key = (issue_type, severity, description, action)

        if key not in grouped_issues:
            grouped_issues[key] = {
                "issue_type": issue_type,
                "severity": severity,
                "description": description,
                "recommended_action": action,
                "count": 0
            }

        grouped_issues[key]["count"] += 1

    safe_issues = list(grouped_issues.values())

    severity_counts = {
        "Critical": sum(
            item["count"]
            for item in safe_issues
            if item["severity"] == "Critical"
        ),
        "Warning": sum(
            item["count"]
            for item in safe_issues
            if item["severity"] == "Warning"
        ),
        "Other": sum(
            item["count"]
            for item in safe_issues
            if item["severity"] not in ("Critical", "Warning")
        )
    }

    payload = {
        "week_start_date": selected_week.isoformat(),
        "total_issues": len(issues),
        "severity_counts": severity_counts,
        "grouped_issues": safe_issues,
        "scenario_sweep": scenario_result or {
            "status": "not_run",
            "reason": "Scénáře nebylo možné bezpečně ověřit."
        }
    }

    prompt = f"""
Jsi rozhodovací AI-pomocník pro manažera systému AI Shift Planner. Odpovídej výhradně česky.

VALIDAČNÍ DATA (výsledek přesné kontroly v Pythonu):
{json.dumps(payload, ensure_ascii=False, indent=2)}

TVŮJ ÚKOL:
Vyhodnoť souhrn všech hypotetických kombinací souhlasu, které ověřil Python/MILP. Neopakuj validační tabulku.
- Vysvětli, zda existuje kombinace, při které lze rozvrh sestavit.
- Rozliš „alespoň jedna kombinace funguje“ od „každá kombinace od tohoto počtu souhlasů funguje“.
- Pokud jsou některé výsledky neznámé kvůli časovému limitu, nesmíš je označit jako neproveditelné.
- Doporuč manažerovi, které skutečné odpovědi je třeba získat; simulace není souhlas zaměstnanců.

PRAVIDLA:
- Piš výhradně česky, maximálně 70 slov.
- Používej pouze souhrnné výsledky z Pythonu. Nevymýšlej čísla ani provozní důsledky.
- Nikdy nenavrhuj obcházení smluvních dnů, povinného volna, souhlasu ani minimálního odpočinku 11/35 hodin.
- Neměň databázi, preference, validační výsledky ani rozvrh. Konečné rozhodnutí náleží manažerovi.
- Jasně uveď, že jde o hypotetické kombinace, nikoli skutečné odpovědi zaměstnanců.

Vrať stručný závěr pro manažera.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty analysis.")

    return response.text


# ==========================================
# 2.3. AI PLANNING ASSISTANT
# ==========================================
def generate_ai_planning_assistant(
    active_employees,
    week_preferences,
    shift_requirements,
    outcome,
    selected_week,
    failure_type="solver_infeasible"
):
    """
    Gemini analyzes an unsuccessful scheduling attempt.

    Only aggregated and anonymized information is sent.
    Gemini proposes scenarios but never changes data or constraints.
    """

    client = init_gemini()

    employees = active_employees.copy()
    preferences = week_preferences.copy()
    requirements = shift_requirements.copy()

    # --------------------------------------
    # Employee contract summary
    # --------------------------------------
    contract_distribution = {}

    if not employees.empty:
        for contract_days, group in employees.groupby(
            "work_days_per_week"
        ):
            contract_distribution[str(contract_days)] = int(len(group))

    total_employees = int(len(employees))

    total_contract_days = 0

    if not employees.empty:
        total_contract_days = int(
            pd.to_numeric(
                employees["work_days_per_week"],
                errors="coerce"
            ).fillna(0).sum()
        )

    # --------------------------------------
    # Preference summary
    # --------------------------------------
    preference_counts = {
        "Morning": 0,
        "Evening": 0,
        "Flexible": 0,
        "Unknown": 0
    }

    consent_counts = {
        "Yes": 0,
        "No": 0,
        "Unknown": 0
    }

    days_off_distribution = {}

    if not preferences.empty:

        for value, count in preferences[
            "preferred_shift"
        ].fillna("Unknown").value_counts().items():

            key = str(value)

            if key in preference_counts:
                preference_counts[key] += int(count)
            else:
                preference_counts["Unknown"] += int(count)

        for value, count in preferences[
            "long_shift_consent"
        ].fillna("Unknown").value_counts().items():

            key = str(value)

            if key in consent_counts:
                consent_counts[key] += int(count)
            else:
                consent_counts["Unknown"] += int(count)

        for days in preferences["required_days_off"]:
            if isinstance(days, list):
                for day in days:
                    day_name = str(day)
                    days_off_distribution[day_name] = (
                        days_off_distribution.get(day_name, 0) + 1
                    )

    # --------------------------------------
    # Shift demand summary
    # --------------------------------------
    shift_demand = {
        "Morning": 0,
        "Evening": 0,
        "Long": 0
    }

    daily_positions = 0
    requirement_summary = []

    if not requirements.empty:

        req = requirements.copy()

        if "is_active" in req.columns:
            req = req[req["is_active"] == True].copy()

        if not req.empty:

            for shift in SHIFT_ORDER:
                values = pd.to_numeric(
                    req.loc[
                        req["shift_type"] == shift,
                        "required_employees"
                    ],
                    errors="coerce"
                ).fillna(0)

                shift_demand[shift] = int(values.sum())

            daily_positions = int(
                sum(shift_demand.values())
            )

            for _, row in req.iterrows():
                requirement_summary.append({
                    "shift_type": str(row["shift_type"]),
                    "required_employees_per_day": int(
                        row["required_employees"]
                    ),
                    "start_time": str(row["start_time"]),
                    "end_time": str(row["end_time"])
                })

    weekly_positions = daily_positions * 7

    # --------------------------------------
    # Failure classification
    # --------------------------------------
    failure_messages = {
        "solver_infeasible": (
            "The mathematical optimizer did not find a feasible solution."
        ),
        "weekly_rest_check_failed": (
            "The optimizer produced an allocation, but the independent "
            "35-hour weekly-rest check did not pass."
        ),
        "execution_error": (
            "The scheduling process stopped because of an execution error. "
            "The exact technical error is not shared with Gemini."
        )
    }

    failure_description = failure_messages.get(
        failure_type,
        "The scheduling process did not produce an approved schedule."
    )

    safe_outcome = {
        "feasible": bool(outcome.get("feasible", False)),
        "assigned_positions": int(
            outcome.get("assigned_positions", 0)
        ),
        "unassigned_positions": int(
            outcome.get("unassigned_positions", 0)
        ),
        "failure_category": failure_type,
        "failure_description": failure_description
    }

    # --------------------------------------
    # Deterministic evidence-based diagnostics
    # --------------------------------------
    weekday_keys = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]
    daily_capacity_checks = []
    pref_by_employee = {}
    if not preferences.empty and "employee_id" in preferences.columns:
        pref_by_employee = {
            row["employee_id"]: row
            for _, row in preferences.iterrows()
        }

    daily_required_positions = daily_positions
    for day_name in weekday_keys:
        unavailable_ids = set()
        for employee_id, pref in pref_by_employee.items():
            days_off = pref.get("required_days_off")
            if isinstance(days_off, list):
                normalized = [normalize_weekday(day) for day in days_off]
                if day_name in normalized:
                    unavailable_ids.add(employee_id)

        available_upper_bound = max(0, total_employees - len(unavailable_ids))
        daily_capacity_checks.append({
            "weekday": day_name,
            "employees_with_no_requested_day_off": available_upper_bound,
            "required_positions": daily_required_positions,
            "simple_daily_headcount_gap": max(
                0, daily_required_positions - available_upper_bound
            )
        })

    long_required_per_day = shift_demand.get("Long", 0)
    explicit_yes_count = consent_counts.get("Yes", 0)
    evidence_diagnostics = {
        "weekly_contract_days_vs_weekly_positions": {
            "contract_workdays": total_contract_days,
            "required_weekly_positions": weekly_positions,
            "difference_contract_days_minus_positions": (
                total_contract_days - weekly_positions
            ),
            "is_exact_match": total_contract_days == weekly_positions
        },
        "daily_headcount_upper_bound_checks": daily_capacity_checks,
        "long_shift_consent": {
            "employees_with_explicit_yes": explicit_yes_count,
            "long_positions_required_per_day": long_required_per_day,
            "note": (
                "This is an aggregate comparison only; it does not prove "
                "that consented employees are available on each required date."
            )
        }
    }

    # --------------------------------------
    # Safe anonymized payload
    # --------------------------------------
    payload = {
        "week_start_date": selected_week.isoformat(),
        "employees": {
            "total_active_employees": total_employees,
            "contract_workdays_distribution": contract_distribution,
            "total_contract_workdays_per_week": total_contract_days
        },
        "preferences": {
            "preferred_shift_counts": preference_counts,
            "long_shift_consent_counts": consent_counts,
            "days_off_frequency_by_weekday": days_off_distribution
        },
        "shift_requirements": {
            "employees_required_per_shift_type_per_day": shift_demand,
            "total_positions_per_day": daily_positions,
            "total_positions_per_week": weekly_positions,
            "requirements": requirement_summary
        },
        "scheduling_result": safe_outcome,
        "deterministic_diagnostics": evidence_diagnostics
    }

    prompt = f"""
You are the AI Planning Assistant of an employee shift-planning system.

Your task is to help a manager understand why a scheduling attempt
was unsuccessful and identify safe options for further investigation.

SCHEDULING DATA:
{json.dumps(payload, ensure_ascii=False, indent=2)}

YOUR TASKS:

1. Explain the scheduling result in understandable language.
2. First review the section "deterministic_diagnostics". Treat its calculated values as verified facts.
3. Identify concrete capacity mismatches by weekday only when the supplied calculations show a positive gap.
4. Compare total weekly contract workdays with total weekly shift positions.
5. Review the aggregated Long Shift consent information and its stated limitation.
5. Review the aggregated shift preferences and requested days off.
6. Suggest up to three practical scenarios for the manager.
7. Use a compact manager report structure:
   - Stav (Připraveno / Vyžaduje pozornost / Blokováno)
   - 3 key facts or metrics, only when supported by data
   - Stručný závěr (2–3 sentences)
   - Doporučený krok manažera
   - Podrobnosti with evidence labels (Potvrzený fakt / Hypotéza / Nedostatek údajů).
8. For every scenario, explain:
   - what the manager could investigate or request;
   - which information or input may need to be updated;
   - what must be checked before another scheduling attempt.
8. Distinguish confirmed facts from possible explanations.
9. If the supplied data is insufficient to identify the cause,
   say so clearly and recommend what should be checked next.

IMPORTANT SYSTEM RULES:

- Do not invent facts, employees, staffing shortages or availability.
- A positive daily headcount gap in deterministic diagnostics is a confirmed aggregate shortage for that day.
- A zero gap is not proof of feasibility: daily rest, weekly rest, shift compatibility and exact workday allocation may still make the model infeasible.
- Do not claim an exact mathematical cause unless the supplied diagnostic evidence proves it.
- Do not identify individual employees.
- Do not request or infer personal information.
- Do not recommend changing or ignoring hard constraints.
- Never suggest violating contract workdays or mandatory days off.
- Never suggest assigning a Long Shift without explicit Yes consent.
- Never suggest violating the 11-hour daily rest or 35-hour weekly rest rules.
- Employee shift preferences are soft preferences and may be reviewed
  only through a voluntary, updated employee submission.
- Mandatory days off are not soft preferences. They must not be silently
  changed by the manager or by the AI.
- Do not directly change employee data, preferences, shift requirements,
  database records or schedules.
- Do not generate a final employee-to-shift assignment.
- Do not claim that a proposed scenario is feasible before the
  mathematical optimizer has checked it.
- If capacity appears insufficient, recommend that the manager verify
  staffing requirements and available staffing. Do not assume that
  hiring or changing contracts is automatically necessary.
- The manager makes the final decision.
- Piš výhradně česky, profesionálně a stručně.
- Používej krátké nadpisy a odrážky.
- U každého závěru označ, zda jde o potvrzený fakt, nebo hypotézu.
- Pokud data neumožňují určit přesnou příčinu, výslovně to přiznej.
- Nevydávej možné příčiny za prokázané.
- Závažnost uveď nenápadně, nikoli jako hlavní sdělení.

Zakonči krátkou částí „Další krok manažera“.
Vrať pouze zprávu pro manažera v češtině.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty planning report.")

    return response.text




# ==========================================
# 2.4. AI DECISION SUPPORT
# ==========================================
def calculate_decision_metrics(
    run_id,
    assignments,
    active_employees,
    week_preferences,
    shift_requirements
):
    """
    Calculate transparent, deterministic metrics for one saved schedule.
    Only aggregated metrics are passed to Gemini; employee identifiers
    are used locally for matching and are never included in the AI payload.
    """

    schedule = assignments.copy()
    employees = active_employees.copy()
    preferences = week_preferences.copy()
    requirements = shift_requirements.copy()

    if schedule.empty:
        raise ValueError(f"Schedule run {run_id} contains no assignments.")

    required_columns = {
        "employee_id", "work_date", "shift_type",
        "start_time", "end_time", "break_minutes"
    }
    missing_columns = required_columns - set(schedule.columns)
    if missing_columns:
        raise ValueError(
            "Schedule assignments are missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    schedule["work_date"] = pd.to_datetime(
        schedule["work_date"], errors="coerce"
    ).dt.date

    if schedule["work_date"].isna().any():
        raise ValueError(
            f"Schedule run {run_id} contains invalid work dates."
        )

    schedule["employee_id"] = schedule["employee_id"].astype(str)
    employees["employee_id"] = employees["employee_id"].astype(str)
    preferences["employee_id"] = preferences["employee_id"].astype(str)

    if "is_active" in requirements.columns:
        requirements = requirements[
            requirements["is_active"] == True
        ].copy()

    expected_positions = 0
    if not requirements.empty:
        expected_positions = int(
            pd.to_numeric(
                requirements["required_employees"], errors="coerce"
            ).fillna(0).sum() * 7
        )

    assigned_positions = int(len(schedule))
    coverage_pct = (
        round(assigned_positions / expected_positions * 100, 1)
        if expected_positions else None
    )

    # Calculate net working hours from shift duration minus break time.
    def minutes_from_value(value):
        if isinstance(value, time):
            return value.hour * 60 + value.minute
        parts = str(value).split(":")
        return int(parts[0]) * 60 + int(parts[1])

    schedule["net_hours"] = schedule.apply(
        lambda row: (
            (
                (minutes_from_value(row["end_time"])
                 - minutes_from_value(row["start_time"])) % 1440
            ) - float(row["break_minutes"] or 0)
        ) / 60,
        axis=1
    )

    hours_by_shift = {}
    shift_counts = {}
    for shift in SHIFT_ORDER:
        subset = schedule[schedule["shift_type"] == shift]
        shift_counts[shift] = int(len(subset))
        hours_by_shift[shift] = round(
            float(subset["net_hours"].sum()), 1
        )

    total_net_hours = round(float(schedule["net_hours"].sum()), 1)

    # Deterministic daily/weekly rest metrics for variant comparison.
    def minutes_value(value):
        if isinstance(value, time):
            return value.hour * 60 + value.minute
        parts = str(value).split(":")
        return int(parts[0]) * 60 + int(parts[1])

    week_start = min(schedule["work_date"].tolist())
    daily_rest_checked = 0
    daily_rest_compliant = 0
    weekly_rest_checked = 0
    weekly_rest_compliant = 0
    smallest_daily_rest = None
    smallest_weekly_rest = None

    for employee_id in employees["employee_id"].astype(str).tolist():
        employee_rows = schedule[schedule["employee_id"] == employee_id].copy()
        if employee_rows.empty:
            continue

        intervals = []
        for _, assignment in employee_rows.iterrows():
            day_offset = (assignment["work_date"] - week_start).days
            start_min = day_offset * 1440 + minutes_value(assignment["start_time"])
            end_min = day_offset * 1440 + minutes_value(assignment["end_time"])
            if end_min <= start_min:
                end_min += 1440
            intervals.append((start_min, end_min))
        intervals.sort()

        gaps = []
        for idx in range(len(intervals) - 1):
            gaps.append((intervals[idx + 1][0] - intervals[idx][1]) / 60)
        gaps.append((intervals[0][0] + 7 * 1440 - intervals[-1][1]) / 60)

        if gaps:
            daily_rest_checked += 1
            employee_min_daily = min(gaps)
            smallest_daily_rest = (
                employee_min_daily if smallest_daily_rest is None
                else min(smallest_daily_rest, employee_min_daily)
            )
            if employee_min_daily >= MIN_DAILY_REST_HOURS:
                daily_rest_compliant += 1

            weekly_rest_checked += 1
            employee_max_weekly = max(gaps)
            smallest_weekly_rest = (
                employee_max_weekly if smallest_weekly_rest is None
                else min(smallest_weekly_rest, employee_max_weekly)
            )
            if employee_max_weekly >= MIN_WEEKLY_REST_HOURS:
                weekly_rest_compliant += 1

    employee_hours = schedule.groupby("employee_id")["net_hours"].sum()
    hours_distribution = {
        "employees_with_assignments": int(employee_hours.size),
        "minimum_hours_per_employee": round(float(employee_hours.min()), 1) if not employee_hours.empty else None,
        "maximum_hours_per_employee": round(float(employee_hours.max()), 1) if not employee_hours.empty else None,
        "range_hours_per_employee": round(float(employee_hours.max() - employee_hours.min()), 1) if not employee_hours.empty else None,
    }

    # Match each employee's actual assignments with contract and preferences.
    pref_by_employee = {
        row["employee_id"]: row
        for _, row in preferences.iterrows()
    }
    employee_by_id = {
        row["employee_id"]: row
        for _, row in employees.iterrows()
    }

    contract_checked = 0
    contract_compliant = 0
    days_off_checked = 0
    days_off_compliant = 0
    long_consent_violations = 0
    multiple_long_violations = 0
    duplicate_day_violations = int(
        schedule.duplicated(["employee_id", "work_date"]).sum()
    )

    for employee_id, employee in employee_by_id.items():
        employee_rows = schedule[
            schedule["employee_id"] == employee_id
        ]
        worked_days = set(employee_rows["work_date"].tolist())

        contract_checked += 1
        expected_workdays = int(employee["work_days_per_week"])
        if len(worked_days) == expected_workdays:
            contract_compliant += 1

        pref = pref_by_employee.get(employee_id)
        if pref is not None:
            required_days_off = pref.get("required_days_off")
            if isinstance(required_days_off, list):
                days_off_checked += 1
                weekdays = {
                    normalize_weekday(day_name)
                    for day_name in required_days_off
                    if normalize_weekday(day_name) is not None
                }
                actual_worked_weekdays = {
                    day.strftime("%A") for day in worked_days
                }
                if not (weekdays & actual_worked_weekdays):
                    days_off_compliant += 1

            long_count = int(
                (employee_rows["shift_type"] == "Long").sum()
            )
            if long_count and pref.get("long_shift_consent") != "Yes":
                long_consent_violations += long_count
            if long_count > 1:
                multiple_long_violations += 1

    # Preference match is measured only where a clear Morning/Evening
    # preference exists. Flexible and Long assignments are excluded.
    preference_eligible = 0
    preference_matches = 0
    for _, row in schedule.iterrows():
        pref = pref_by_employee.get(row["employee_id"])
        if pref is None:
            continue
        preferred = pref.get("preferred_shift")
        actual = row["shift_type"]
        if preferred in ("Morning", "Evening") and actual in (
            "Morning", "Evening"
        ):
            preference_eligible += 1
            if actual == preferred:
                preference_matches += 1

    preference_match_pct = (
        round(preference_matches / preference_eligible * 100, 1)
        if preference_eligible else None
    )

    # A variant is fully compliant only when all measured hard checks pass.
    # The optimizer's Feasible status is retained, but is not used as a substitute
    # for the independent checks below.
    hard_checks = {
        "coverage_complete": coverage_pct is not None and coverage_pct >= 100.0,
        "daily_rest_compliant": daily_rest_checked > 0 and daily_rest_compliant == daily_rest_checked,
        "weekly_rest_compliant": weekly_rest_checked > 0 and weekly_rest_compliant == weekly_rest_checked,
        "contract_days_compliant": contract_checked > 0 and contract_compliant == contract_checked,
        "requested_days_off_compliant": days_off_checked > 0 and days_off_compliant == days_off_checked,
        "no_long_without_consent": long_consent_violations == 0,
        "no_duplicate_employee_day": duplicate_day_violations == 0,
    }
    hard_constraints_passed = all(hard_checks.values())

    return {
        "variant": f"Běh {int(run_id)}",
        "hard_constraints_passed": hard_constraints_passed,
        "hard_constraint_checks": hard_checks,
        "run_id": int(run_id),
        "assigned_positions": assigned_positions,
        "expected_positions": expected_positions,
        "coverage_percent": coverage_pct,
        "shift_counts": shift_counts,
        "net_hours_by_shift": hours_by_shift,
        "total_net_hours": total_net_hours,
        "hours_distribution": hours_distribution,
        "daily_rest_compliance": {
            "employees_meeting_minimum_rest": daily_rest_compliant,
            "employees_checked": daily_rest_checked,
            "minimum_observed_rest_hours": round(smallest_daily_rest, 1) if smallest_daily_rest is not None else None,
            "required_rest_hours": MIN_DAILY_REST_HOURS
        },
        "weekly_rest_compliance": {
            "employees_meeting_minimum_rest": weekly_rest_compliant,
            "employees_checked": weekly_rest_checked,
            "minimum_observed_longest_rest_hours": round(smallest_weekly_rest, 1) if smallest_weekly_rest is not None else None,
            "required_rest_hours": MIN_WEEKLY_REST_HOURS
        },
        "contract_compliance": {
            "employees_meeting_exact_workdays": contract_compliant,
            "employees_checked": contract_checked
        },
        "requested_days_off_compliance": {
            "employees_respecting_requested_days_off": days_off_compliant,
            "employees_checked": days_off_checked
        },
        "preference_match": {
            "matched_assignments": preference_matches,
            "eligible_assignments": preference_eligible,
            "match_percent": preference_match_pct
        },
        "constraint_checks": {
            "long_without_explicit_consent": long_consent_violations,
            "employees_with_more_than_one_long_shift": multiple_long_violations,
            "duplicate_employee_day_assignments": duplicate_day_violations
        }
    }




def compare_schedule_assignments(run_a_id, assignments_a, run_b_id, assignments_b):
    """
    Compare two saved schedules at the actual assignment level.
    Employee identifiers are used only locally and are never returned.
    """

    required = {
        "employee_id", "work_date", "branch_id", "shift_type",
        "start_time", "end_time", "break_minutes"
    }

    for run_id, frame in (
        (run_a_id, assignments_a),
        (run_b_id, assignments_b)
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"Run {run_id} is missing columns required for assignment "
                "comparison: " + ", ".join(sorted(missing))
            )
        if frame.empty:
            raise ValueError(
                f"Run {run_id} contains no assignments to compare."
            )

    def prepare(frame):
        result = frame.copy()
        result["employee_id"] = result["employee_id"].astype(str)
        result["work_date"] = pd.to_datetime(
            result["work_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

        if result["work_date"].isna().any():
            raise ValueError(
                "A schedule contains an invalid work date."
            )

        for column in (
            "branch_id", "shift_type", "start_time",
            "end_time", "break_minutes"
        ):
            result[column] = result[column].fillna("").astype(str)

        return result

    a = prepare(assignments_a)
    b = prepare(assignments_b)

    slot_columns = [
        "work_date", "branch_id", "shift_type",
        "start_time", "end_time", "break_minutes"
    ]

    def grouped_assignments(frame):
        grouped = {}
        for slot_key, group in frame.groupby(
            slot_columns, dropna=False, sort=False
        ):
            if not isinstance(slot_key, tuple):
                slot_key = (slot_key,)
            grouped[slot_key] = set(group["employee_id"].tolist())
        return grouped

    slots_a = grouped_assignments(a)
    slots_b = grouped_assignments(b)

    keys_a = set(slots_a)
    keys_b = set(slots_b)
    common_keys = keys_a & keys_b

    changed_slots = 0
    changed_employee_entries = 0

    for key in common_keys:
        employees_a = slots_a[key]
        employees_b = slots_b[key]
        if employees_a != employees_b:
            changed_slots += 1
            changed_employee_entries += len(
                employees_a.symmetric_difference(employees_b)
            )

    # Count how many employees have a different set of assigned shifts.
    def employee_signatures(frame):
        signatures = {}
        for _, row in frame.iterrows():
            employee_id = row["employee_id"]
            slot = tuple(row[column] for column in slot_columns)
            signatures.setdefault(employee_id, set()).add(slot)
        return signatures

    signatures_a = employee_signatures(a)
    signatures_b = employee_signatures(b)
    all_employee_ids = set(signatures_a) | set(signatures_b)
    employees_with_changed_schedules = sum(
        signatures_a.get(employee_id, set())
        != signatures_b.get(employee_id, set())
        for employee_id in all_employee_ids
    )

    # Compare staffing counts for each date / branch / shift combination.
    bucket_columns = ["work_date", "branch_id", "shift_type"]
    counts_a = a.groupby(bucket_columns).size().to_dict()
    counts_b = b.groupby(bucket_columns).size().to_dict()
    all_buckets = set(counts_a) | set(counts_b)
    buckets_with_different_counts = sum(
        counts_a.get(bucket, 0) != counts_b.get(bucket, 0)
        for bucket in all_buckets
    )

    return {
        "comparison": f"Běh {int(run_a_id)} vs. běh {int(run_b_id)}",
        "run_a_id": int(run_a_id),
        "run_b_id": int(run_b_id),
        "total_assignments_run_a": int(len(a)),
        "total_assignments_run_b": int(len(b)),
        "common_shift_slots": int(len(common_keys)),
        "slots_with_different_employee_assignments": int(changed_slots),
        "employee_to_slot_entries_changed": int(
            changed_employee_entries
        ),
        "employees_with_changed_weekly_schedules": int(
            employees_with_changed_schedules
        ),
        "date_branch_shift_buckets_with_different_staffing": int(
            buckets_with_different_counts
        ),
        "slot_groups_only_in_run_a": int(len(keys_a - keys_b)),
        "slot_groups_only_in_run_b": int(len(keys_b - keys_a))
    }


def generate_ai_decision_support(metrics, selected_week, assignment_comparisons=None):
    """
    Gemini compares up to three saved variants using deterministic metrics.
    It must not recommend a variant that fails a measured hard constraint.
    """

    client = init_gemini()

    safe_payload = {
        "week_start_date": selected_week.isoformat(),
        "number_of_variants": len(metrics),
        "comparison_scope_note": (
            "Denní a týdenní odpočinek jsou vypočteny deterministicky z uložených "
            "přiřazení a uvedeny v metrikách každé varianty."
        ),
        "variants": metrics,
        "actual_assignment_comparisons": assignment_comparisons or []
    }

    prompt = f"""
Jsi modul podpory rozhodování s umělou inteligencí v systému plánování směn.

Porovnej uložené varianty rozvrhu podle souhrnných ukazatelů
 a anonymizovaných výsledků porovnání skutečného přiřazení směn uvedených níže.
Varianty s hard_constraints_passed=false označ jako nevyhovující a nikdy je
nedoporučuj jako plně přípustné.

DATA PRO POROVNÁNÍ ROZVRHŮ:
{json.dumps(safe_payload, ensure_ascii=False, indent=2)}

ÚKOLY:
0. Začni stručným stavem (Vyžaduje pozornost / Doporučení připraveno), uveď
   3–4 nejdůležitější ověřené ukazatele, krátký závěr (2–3 věty),
   doporučený krok manažera a podrobnosti v rozbalitelné logice textu.
   Závažnost uveď pouze nenápadně.
1. Porovnej varianty pomocí stejných ukazatelů a vysvětli podstatné rozdíly.
2. Zhodnoť pokrytí směn, čistý počet pracovních hodin a rozdělení hodin mezi zaměstnance.
3. Porovnej dodržení minimálně 11 hodin denního a 35 hodin týdenního odpočinku.
   Použij pouze vypočtené metriky a upozorni na neúplné údaje.
4. Zhodnoť dodržení smluvního počtu pracovních dnů a požadovaných dnů volna.
3. Zhodnoť procento splnění preferencí a uveď počet způsobilých přiřazení,
   který byl použit jako základ výpočtu.
4. Upozorni na zaznamenané směny Long bez souhlasu, opakované směny Long
   nebo duplicitní přiřazení zaměstnance v jednom dni.
5. Urči nejsilnější a nejslabší stránky každé varianty.
6. Na základě dodaných údajů doporuč, která varianta se jeví jako nejlepší,
   a vysvětli související kompromisy.
7. Pokud jsou ukazatele shodné nebo neúplné, otevřeně to uveď a nevytvářej
   umělé pořadí variant.
8. Zhodnoť skutečné rozdíly v přiřazení mezi každou dvojicí běhů:
   změněná směnová místa, změněná přiřazení zaměstnanců ke směnám,
   zaměstnance se změněným týdenním rozvrhem, rozdíly v počtu pracovníků
   podle data, pobočky a směny a skupiny směn přítomné pouze v jedné variantě.
9. Zakonči zprávu krátkou částí s názvem „Další rozhodnutí manažera“.

DŮLEŽITÁ PRAVIDLA:
- Používej pouze dodané ukazatele. Nevymýšlej si fakta ani příčiny.
- Označení běhu jako proveditelného samo o sobě nedokazuje splnění všech
  možných právních nebo provozních požadavků.
- Nejprve vyhodnoť hard_constraints_passed a hard_constraint_checks.
  Variantu s nevyhovujícími kontrolami označ „Nevyhovuje kontrolám“.
  Nedoporučuj ji jako nejlepší nebo plně přípustnou; uveď konkrétní
  nevyhovující kontroly. Pokud žádná varianta neprojde, řekni to výslovně.
- Netvrď, že byla kontrolována metrika, která v datech chybí.
- U odpočinku používej pouze hodnoty z dodaných výpočtů; nevydávej samotnou proveditelnost za důkaz právního souladu.
- Neodvozuj totožnost zaměstnanců ani nepopisuj jednotlivé zaměstnance.
- Údaje o rozdílech v přiřazení jsou pouze souhrnné počty. Vysvětli,
  co měří, ale nevymýšlej, kteří zaměstnanci se změnili ani proč.
- Nedoporučuj porušení smluv, požadovaných dnů volna, souhlasu,
  denního odpočinku ani týdenního odpočinku.
- Neměň, nevytvářej, neschvaluj ani nezveřejňuj žádný rozvrh.
- Netvrď, že Gemini je matematický optimalizátor.
- Konečné rozhodnutí vždy provádí manažer.
- Jasně odděluj naměřené výsledky od doporučení.
- Celý výstup napiš výhradně česky, spisovným a profesionálním jazykem.
  Používej české nadpisy a stručné odrážky. Nepoužívej angličtinu.

Vrať pouze srovnávací zprávu pro manažera v češtině.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini nevrátil žádnou zprávu podpory rozhodování.")

    return response.text


# ==========================================
# 3. DATABASE FUNCTIONS
# ==========================================
def load_table(table_name):
    response = supabase.table(table_name).select("*").execute()
    return pd.DataFrame(response.data or [])


def get_monday():
    today = date.today()
    return today - timedelta(days=today.weekday())


def save_validation_issues(issues, selected_week):
    week_label = selected_week.isoformat()
    current_issue_keys = set()
    records = []

    for issue in issues:
        employee_id = issue.get("employee_id")
        issue_type = issue["issue_type"]

        current_issue_keys.add((
            str(employee_id) if employee_id is not None else None,
            str(issue_type)
        ))

        records.append({
            "run_id": None,
            "employee_id": employee_id,
            "week_start_date": week_label,
            "work_date": None,
            "issue_type": issue_type,
            "severity": issue["severity"],
            "description": f"Week starting {week_label}. {issue['description']}",
            "recommended_action": issue.get("recommended_action"),
            "resolution_status": "Open"
        })

    if records:
        supabase.table("validation_issues").upsert(
            records,
            on_conflict="week_start_date,employee_id,issue_type"
        ).execute()

    existing = (
        supabase.table("validation_issues")
        .select("issue_id,employee_id,issue_type")
        .eq("week_start_date", week_label)
        .eq("resolution_status", "Open")
        .execute()
    ).data or []

    resolved_count = 0

    for old in existing:
        old_key = (
            str(old["employee_id"])
            if old.get("employee_id") is not None else None,
            str(old["issue_type"])
        )

        if old_key not in current_issue_keys:
            supabase.table("validation_issues").update(
                {"resolution_status": "Resolved"}
            ).eq(
                "issue_id", old["issue_id"]
            ).eq(
                "resolution_status", "Open"
            ).execute()

            resolved_count += 1

    return {
        "saved_count": len(records),
        "resolved_count": resolved_count
    }


# ==========================================
# WEEKDAY NORMALIZATION
# ==========================================
WEEKDAY_ALIASES = {
    "monday": "Monday", "pondeli": "Monday",
    "tuesday": "Tuesday", "utery": "Tuesday",
    "wednesday": "Wednesday", "streda": "Wednesday",
    "thursday": "Thursday", "ctvrtek": "Thursday",
    "friday": "Friday", "patek": "Friday",
    "saturday": "Saturday", "sobota": "Saturday",
    "sunday": "Sunday", "nedele": "Sunday",
}

def normalize_weekday(value):
    """Return a canonical English weekday for stored English/Czech values."""
    if value is None:
        return None
    normalized = unicodedata.normalize("NFKD", str(value).strip().casefold())
    normalized = "".join(
        character for character in normalized
        if not unicodedata.combining(character)
    )
    return WEEKDAY_ALIASES.get(normalized)


# ==========================================
# 4. VALIDATION ENGINE
# ==========================================
def validate_week_data(active_employees, week_preferences):
    issues = []

    # Database values are stored in a canonical language-independent format.
    weekdays = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    valid_shifts = ["Morning", "Evening", "Flexible"]
    valid_consent = ["Yes", "No", "Unknown"]

    submissions = {}

    if not week_preferences.empty:
        for _, row in week_preferences.iterrows():
            submissions[row["employee_id"]] = row

    for _, employee in active_employees.iterrows():
        employee_id = employee["employee_id"]
        work_days = int(employee["work_days_per_week"])
        days_off = int(employee["days_off_per_week"])

        if work_days + days_off != 7:
            issues.append({
                "employee_id": employee_id,
                "issue_type": "INVALID_CONTRACT",
                "severity": "Critical",
                "description": "Working days and days off do not add up to 7.",
                "recommended_action": "Check the employee contract data."
            })

        if employee_id not in submissions:
            issues.append({
                "employee_id": employee_id,
                "issue_type": "MISSING_SUBMISSION",
                "severity": "Critical",
                "description": "Employee has not submitted weekly preferences.",
                "recommended_action": "Request the employee to complete the form."
            })
            continue

        submission = submissions[employee_id]

        if submission.get("submission_status") != "Received":
            issues.append({
                "employee_id": employee_id,
                "issue_type": "INVALID_SUBMISSION_STATUS",
                "severity": "Critical",
                "description": "Submission is not marked as Received.",
                "recommended_action": "Check and correct the submission."
            })
            continue

        selected_days = submission.get("required_days_off")

        if not isinstance(selected_days, list):
            issues.append({
                "employee_id": employee_id,
                "issue_type": "INVALID_DAYS_OFF",
                "severity": "Critical",
                "description": "Days off are missing or have an invalid format.",
                "recommended_action": "Ask the employee to submit days off again."
            })
        else:
            if len(selected_days) != days_off:
                issues.append({
                    "employee_id": employee_id,
                    "issue_type": "WRONG_DAYS_OFF_COUNT",
                    "severity": "Critical",
                    "description": (
                        f"Contract requires {days_off} days off, "
                        f"but employee selected {len(selected_days)}."
                    ),
                    "recommended_action": (
                        "Ask the employee to select the correct number of days."
                    )
                })

            if len(selected_days) != len(set(map(str, selected_days))):
                issues.append({
                    "employee_id": employee_id,
                    "issue_type": "DUPLICATE_DAYS",
                    "severity": "Critical",
                    "description": "The same day was selected more than once.",
                    "recommended_action": "Correct the selected days off."
                })

            normalized_days = [normalize_weekday(day) for day in selected_days]
            invalid_days = [
                day for day, normalized in zip(selected_days, normalized_days)
                if normalized not in weekdays
            ]

            if invalid_days:
                issues.append({
                    "employee_id": employee_id,
                    "issue_type": "INVALID_WEEKDAY",
                    "severity": "Critical",
                    "description": f"Invalid weekday values: {invalid_days}",
                    "recommended_action": "Use valid weekday names."
                })

        if submission.get("preferred_shift") not in valid_shifts:
            issues.append({
                "employee_id": employee_id,
                "issue_type": "INVALID_SHIFT_PREFERENCE",
                "severity": "Critical",
                "description": "Preferred shift is missing or invalid.",
                "recommended_action": (
                    "Ask the employee to select a valid shift preference."
                )
            })

        consent = submission.get("long_shift_consent")

        if consent not in valid_consent:
            issues.append({
                "employee_id": employee_id,
                "issue_type": "INVALID_LONG_SHIFT_CONSENT",
                "severity": "Critical",
                "description": "Long Shift consent is missing or invalid.",
                "recommended_action": (
                    "Ask the employee to clarify their Long Shift consent."
                )
            })

        elif consent == "Unknown":
            issues.append({
                "employee_id": employee_id,
                "issue_type": "UNKNOWN_LONG_SHIFT_CONSENT",
                "severity": "Critical",
                "description": (
                    "Long Shift consent is Unknown. "
                    "Scheduling is blocked until clarified."
                ),
                "recommended_action": (
                    "Ask the employee to select Yes or No."
                )
            })

    return issues


# ==========================================
# 5. EMPLOYEE AVAILABILITY FORM
# ==========================================
def employee_form():
    apply_light_theme()
    # The application interface is intentionally Czech-only.
    cz = True

    st.title("📅 Formulář dostupnosti zaměstnance" if cz else "📅 Employee Availability Form")

    st.write(
        "Vyplňte prosím svou dostupnost pro nadcházející pracovní týden."
        if cz else
        "Please submit your availability for the upcoming working week."
    )

    try:
        employees = load_table("employees")

        if employees.empty:
            st.warning("Nebyli nalezeni žádní zaměstnanci." if cz else "No employees found.")
            return

        active = employees[
            employees["employment_status"] == "Active"
        ].copy()

        if active.empty:
            st.warning("Nebyli nalezeni žádní aktivní zaměstnanci." if cz else "No active employees found.")
            return

        active = active.sort_values("employee_id")

        employee_id = st.selectbox(
            ("Vaše ID zaměstnance" if cz else "Your Employee ID"),
            active["employee_id"].tolist()
        )

        employee = active[
            active["employee_id"] == employee_id
        ].iloc[0]

        days_off_count = int(employee["days_off_per_week"])
        work_days = int(employee["work_days_per_week"])

        st.info(
            (
                f"Vaše smlouva: {work_days} pracovních dnů "
                f"a {days_off_count} dnů volna týdně."
            ) if cz else (
                f"Your contract: {work_days} working days "
                f"and {days_off_count} days off per week."
            )
        )

        st.divider()

        week_start = st.date_input(
            ("Týden začínající v pondělí" if cz else "Week starting on (Monday)"),
            value=get_monday()
        )

        prague_tz = ZoneInfo("Europe/Prague")
        now_local = datetime.now(prague_tz)
        current_monday = now_local.date() - timedelta(days=now_local.weekday())
        submission_deadline = datetime.combine(
            week_start - timedelta(days=3),
            time(12, 0),
            tzinfo=prague_tz
        )
        approved_for_form_week = False
        try:
            approved_response = (
                supabase.table("schedule_runs")
                .select("run_id")
                .eq("week_start_date", week_start.isoformat())
                .eq("manager_approval_status", "Approved")
                .limit(1)
                .execute()
            )
            approved_for_form_week = bool(approved_response.data)
        except Exception:
            # Fail closed: do not allow edits when approval state is unknown.
            approved_for_form_week = True

        form_locked = (
            week_start < current_monday
            or now_local >= submission_deadline
            or approved_for_form_week
        )

        if approved_for_form_week:
            st.warning(
                "Tento týden již byl manažerem schválen. Odevzdání je uzamčeno."
            )
        elif form_locked:
            st.warning(
                "Termín odevzdání uplynul. Změny pro tento týden jsou uzamčeny."
                if cz else
                "The submission deadline has passed. Changes for this week are locked."
            )
        else:
            st.info(
                (
                    f"Termín odevzdání: pátek 12:00 ({submission_deadline:%d.%m.%Y %H:%M})."
                    if cz else
                    f"Submission deadline: Friday 12:00 ({submission_deadline:%d %b %Y, %H:%M})."
                )
            )

        weekdays = [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"
        ]
        weekday_labels = {
            "Monday": "Pondělí", "Tuesday": "Úterý",
            "Wednesday": "Středa", "Thursday": "Čtvrtek",
            "Friday": "Pátek", "Saturday": "Sobota",
            "Sunday": "Neděle"
        }

        required_days = st.multiselect(
            (f"Vyberte přesně {days_off_count} dnů volna" if cz else f"Choose exactly {days_off_count} days off"),
            weekdays,
            format_func=lambda day: weekday_labels[day] if cz else day,
            disabled=form_locked
        )

        st.caption(
            (f"Vybráno: {len(required_days)} z {days_off_count} dnů." if cz else f"Selected: {len(required_days)} of {days_off_count} days.")
        )

        preferred_shift = st.selectbox(
            ("Preferovaná směna" if cz else "Preferred shift"),
            ["Morning", "Evening", "Flexible"],
            format_func=lambda value: (
                {"Morning": "Ranní", "Evening": "Večerní", "Flexible": "Flexibilní"}[value]
                if cz else value
            ),
            disabled=form_locked
        )

        consent = st.selectbox(
            ("Souhlasíte s dlouhou směnou (09:00–21:00)?" if cz else "Are you willing to work a Long Shift (09:00–21:00)?"),
            ["Unknown", "Yes", "No"],
            format_func=lambda value: (
                {"Unknown": "Nevyplněno", "Yes": "Ano", "No": "Ne"}[value]
                if cz else value
            ),
            disabled=form_locked
        )

        comment = st.text_area("Další komentář (nepovinné)" if cz else "Additional comment (optional)", disabled=form_locked)

        if st.button("Odeslat dostupnost" if cz else "Submit availability", type="primary", disabled=form_locked):

            if week_start.weekday() != 0:
                st.error("Vybraný týden musí začínat v pondělí." if cz else "The selected week must start on Monday.")

            elif len(required_days) != days_off_count:
                st.error(
                    (f"Vyberte přesně {days_off_count} dnů volna." if cz else f"Please select exactly {days_off_count} days off.")
                )

            else:
                payload = {
                    "employee_id": employee_id,
                    "week_start_date": week_start.isoformat(),
                    "required_days_off": required_days,
                    "preferred_shift": preferred_shift,
                    "long_shift_consent": consent,
                    "submission_status": "Received",
                    "comment": comment,
                    "submitted_at": datetime.now(timezone.utc).isoformat()
                }

                try:
                    supabase.table("weekly_preferences").upsert(
                        payload,
                        on_conflict="employee_id,week_start_date"
                    ).execute()

                    st.success(
                        "Vaše dostupnost byla úspěšně odeslána!" if cz else "Your availability was submitted successfully!"
                    )

                except Exception as e:
                    st.error("Odeslání se nepodařilo uložit." if cz else "Could not save your submission.")
                    st.exception(e)

    except Exception as e:
        st.error("Nepodařilo se načíst údaje zaměstnance." if cz else "Could not load employee data.")
        st.exception(e)


# ==========================================
# 6. SCHEDULING ALGORITHM
# ==========================================
SHIFT_ORDER = ["Morning", "Evening", "Long"]
PREFERENCE_PENALTY = 10.0
MIN_DAILY_REST_HOURS = 11.0
MIN_WEEKLY_REST_HOURS = 35.0


def time_to_minutes(value):
    """Convert a database time value to minutes after midnight."""

    if value is None:
        raise ValueError(
            "A shift requirement is missing a start or end time."
        )

    if isinstance(value, time):
        return value.hour * 60 + value.minute

    parts = str(value).split(":")
    return int(parts[0]) * 60 + int(parts[1])


def prepare_shift_requirements(requirements, branches):
    if requirements.empty:
        raise ValueError("No active shift requirements were found.")

    req = requirements.copy()

    if "is_active" in req.columns:
        req = req[req["is_active"] == True].copy()

    if req.empty:
        raise ValueError("No active shift requirements were found.")

    needed = {
        "branch_id", "shift_type", "start_time", "end_time",
        "required_employees", "break_minutes"
    }

    missing = needed - set(req.columns)

    if missing:
        raise ValueError(
            f"shift_requirements is missing columns: {sorted(missing)}"
        )

    req["required_employees"] = pd.to_numeric(
        req["required_employees"], errors="coerce"
    )

    req["break_minutes"] = pd.to_numeric(
        req["break_minutes"], errors="coerce"
    )

    if req[["required_employees", "break_minutes"]].isna().any().any():
        raise ValueError(
            "Staffing or break values contain empty/non-numeric values."
        )

    if (req["required_employees"] < 1).any():
        raise ValueError(
            "Every active shift requirement must require at least one employee."
        )

    if not set(req["shift_type"]).issubset(set(SHIFT_ORDER)):
        raise ValueError(
            "A shift requirement contains an unsupported shift_type."
        )

    branch_ids = set(branches["branch_id"].astype(str))

    if not set(req["branch_id"].astype(str)).issubset(branch_ids):
        raise ValueError(
            "A shift requirement refers to a branch that was not loaded."
        )

    return req


def load_long_shift_history(selected_week):
    """Count Long assignments per employee in the four preceding weeks."""
    history_start = selected_week - timedelta(days=28)
    runs_response = (
        supabase.table("schedule_runs")
        .select("run_id,week_start_date,run_status")
        .eq("run_status", "Feasible")
        .lt("week_start_date", selected_week.isoformat())
        .gte("week_start_date", history_start.isoformat())
        .order("run_id", desc=True)
        .execute()
    )
    runs = runs_response.data or []
    latest_by_week = {}
    for run in runs:
        week = str(run.get("week_start_date", ""))[:10]
        if week and week not in latest_by_week:
            latest_by_week[week] = int(run["run_id"])

    counts = {}
    last_dates = {}
    for run_id in latest_by_week.values():
        response = (
            supabase.table("schedule_assignments")
            .select("employee_id,work_date,shift_type")
            .eq("run_id", run_id)
            .eq("shift_type", "Long")
            .execute()
        )
        for item in response.data or []:
            employee_id = item["employee_id"]
            work_date = date.fromisoformat(str(item["work_date"])[:10])
            counts[employee_id] = counts.get(employee_id, 0) + 1
            if employee_id not in last_dates or work_date > last_dates[employee_id]:
                last_dates[employee_id] = work_date

    return {"counts": counts, "last_dates": last_dates}


def build_solver_constraints(
    employees, preferences, demand, shift_times,
    long_shift_history=None, selected_week=None
):
    n_emp = len(employees)
    n_days = 7
    n_shifts = len(SHIFT_ORDER)
    n_vars = n_emp * n_days * n_shifts

    def idx(e, d, s):
        return (e * n_days + d) * n_shifts + s

    rows, lows, highs = [], [], []

    def add_constraint(coefficients, lower, upper):
        rows.append(coefficients)
        lows.append(lower)
        highs.append(upper)

    pref_by_id = {
        r["employee_id"]: r for _, r in preferences.iterrows()
    }

    # Exact contracted working days.
    for e, (_, emp) in enumerate(employees.iterrows()):
        coefficients = {}

        for d in range(7):
            for s in range(n_shifts):
                coefficients[idx(e, d, s)] = 1

        add_constraint(
            coefficients,
            int(emp["work_days_per_week"]),
            int(emp["work_days_per_week"])
        )

    # Exact staffing demand for each shift and day.
    for d in range(7):
        for s, shift in enumerate(SHIFT_ORDER):
            coefficients = {
                idx(e, d, s): 1 for e in range(n_emp)
            }

            add_constraint(
                coefficients,
                demand[shift],
                demand[shift]
            )

    # Maximum one shift per employee per day.
    for e in range(n_emp):
        for d in range(7):
            coefficients = {
                idx(e, d, s): 1 for s in range(n_shifts)
            }

            add_constraint(coefficients, 0, 1)

    # Exact mandatory days off.
    weekdays = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    for e, (_, emp) in enumerate(employees.iterrows()):
        pref = pref_by_id[emp["employee_id"]]
        days_off = {
            normalize_weekday(day_name)
            for day_name in pref["required_days_off"]
        }

        for d, day_name in enumerate(weekdays):
            if day_name in days_off:
                coefficients = {
                    idx(e, d, s): 1 for s in range(n_shifts)
                }

                add_constraint(coefficients, 0, 0)

    # Long shifts require explicit consent.
    # Maximum one Long shift per employee per week.
    for e, (_, emp) in enumerate(employees.iterrows()):
        pref = pref_by_id[emp["employee_id"]]

        long_var_indices = [
            idx(e, d, 2) for d in range(7)
        ]

        if pref["long_shift_consent"] != "Yes":
            for var in long_var_indices:
                add_constraint({var: 1}, 0, 0)
        else:
            add_constraint(
                {var: 1 for var in long_var_indices},
                0, 1
            )

    # Minimum 11 hours between shifts, including week wrap.
    for e in range(n_emp):
        for d1 in range(7):
            for s1, sh1 in enumerate(SHIFT_ORDER):

                if sh1 not in shift_times:
                    continue

                start1, end1 = shift_times[sh1]

                for delta in range(1, 7):
                    d2 = (d1 + delta) % 7

                    for s2, sh2 in enumerate(SHIFT_ORDER):

                        if sh2 not in shift_times:
                            continue

                        start2, end2 = shift_times[sh2]

                        rest_hours = (
                            delta * 24
                            + start2 / 60
                            - end1 / 60
                        )

                        if rest_hours < MIN_DAILY_REST_HOURS:
                            add_constraint({
                                idx(e, d1, s1): 1,
                                idx(e, d2, s2): 1
                            }, 0, 1)

    matrix = lil_matrix(
        (len(rows), n_vars),
        dtype=float
    )

    for r, coefficients in enumerate(rows):
        for c, value in coefficients.items():
            matrix[r, c] = value

    lower_bounds = np.zeros(n_vars)
    upper_bounds = np.ones(n_vars)
    integrality = np.ones(n_vars, dtype=int)

    # Preference deviations are soft constraints. Long shifts additionally
    # receive a fairness penalty based on the previous four weeks.
    objective = np.zeros(n_vars)
    history = long_shift_history or {}
    long_counts = history.get("counts", {})
    last_long_dates = history.get("last_dates", {})

    for e, (_, emp) in enumerate(employees.iterrows()):
        pref = pref_by_id[emp["employee_id"]]["preferred_shift"]

        for d in range(7):
            for s, shift in enumerate(SHIFT_ORDER):

                if shift == "Long":
                    employee_id = emp["employee_id"]
                    prior_count = int(long_counts.get(employee_id, 0))
                    last_date = last_long_dates.get(employee_id)
                    recency_penalty = 0.0
                    if last_date is not None and selected_week is not None:
                        days_since_last = max(0, (selected_week - last_date).days)
                        recency_penalty = 20.0 / (days_since_last + 1)
                    objective[idx(e, d, s)] = (
                        0.25 + prior_count * 2.0 + recency_penalty
                    )

                elif (
                    pref in ("Morning", "Evening")
                    and pref != shift
                ):
                    objective[idx(e, d, s)] = PREFERENCE_PENALTY

    return (
        objective,
        integrality,
        Bounds(lower_bounds, upper_bounds),
        LinearConstraint(
            matrix.tocsr(),
            np.array(lows),
            np.array(highs)
        ),
        idx
    )


def calculate_weekly_rest(assignments, employees):
    """Check each employee has at least one cyclic rest interval of 35 hours."""

    problems = []

    for employee_id in employees["employee_id"]:
        rows = assignments[
            assignments["employee_id"] == employee_id
        ]

        if rows.empty:
            problems.append(
                f"{employee_id}: no shifts assigned"
            )
            continue

        intervals = []

        for _, row in rows.iterrows():
            day_offset = (
                row["work_date"] - assignments["work_date"].min()
            ).days

            start = (
                time_to_minutes(row["start_time"]) / 60
                + day_offset * 24
            )

            end = (
                time_to_minutes(row["end_time"]) / 60
                + day_offset * 24
            )

            if end <= start:
                end += 24

            intervals.append((start, end))

        intervals.sort()

        gaps = []

        for i in range(len(intervals) - 1):
            gaps.append(
                intervals[i + 1][0] - intervals[i][1]
            )

        gaps.append(
            intervals[0][0] + 168 - intervals[-1][1]
        )

        if max(gaps) < MIN_WEEKLY_REST_HOURS:
            problems.append(
                f"{employee_id}: longest weekly rest is "
                f"{max(gaps):.1f} hours"
            )

    return problems


def find_long_shift_consent_violations(assignments, preferences):
    """Return assignments that violate the explicit Long Shift consent rule.

    This is a deterministic check over generated assignments. It does not
    modify data or call Gemini.
    """
    required_assignment_columns = {"employee_id", "shift_type"}
    required_preference_columns = {"employee_id", "long_shift_consent"}

    missing_assignments = required_assignment_columns - set(assignments.columns)
    missing_preferences = required_preference_columns - set(preferences.columns)

    if missing_assignments:
        raise ValueError(
            "Assignments are missing columns: "
            + ", ".join(sorted(missing_assignments))
        )
    if missing_preferences:
        raise ValueError(
            "Preferences are missing columns: "
            + ", ".join(sorted(missing_preferences))
        )

    consent_by_employee = (
        preferences.drop_duplicates("employee_id", keep="last")
        .set_index("employee_id")["long_shift_consent"]
        .to_dict()
    )

    violations = []
    long_assignments = assignments[
        assignments["shift_type"].astype(str).str.strip().eq("Long")
    ]

    for _, assignment in long_assignments.iterrows():
        employee_id = assignment["employee_id"]
        consent = consent_by_employee.get(employee_id)

        if consent != "Yes":
            violations.append({
                "employee_id": employee_id,
                "long_shift_consent": consent,
                "work_date": assignment.get("work_date"),
                "branch_id": assignment.get("branch_id"),
                "shift_type": "Long",
                "reason": (
                    "Long Shift requires explicit Yes consent; "
                    f"received {consent!r}."
                )
            })

    return violations


def run_long_shift_consent_self_test():
    """Run isolated positive/negative tests without touching Supabase."""
    test_assignments = pd.DataFrame([
        {"employee_id": "TEST_E01", "shift_type": "Long", "work_date": "2026-11-16"}
    ])

    no_consent = pd.DataFrame([
        {"employee_id": "TEST_E01", "long_shift_consent": "No"}
    ])
    yes_consent = pd.DataFrame([
        {"employee_id": "TEST_E01", "long_shift_consent": "Yes"}
    ])

    no_result = find_long_shift_consent_violations(
        test_assignments, no_consent
    )
    yes_result = find_long_shift_consent_violations(
        test_assignments, yes_consent
    )

    return {
        "no_consent_case_detected": len(no_result) == 1,
        "yes_consent_case_allowed": len(yes_result) == 0,
        "no_consent_details": no_result,
        "yes_consent_details": yes_result
    }


def run_scheduling_algorithm(
    active_employees,
    week_preferences,
    shift_requirements,
    branches,
    selected_week,
    long_shift_history=None,
    solver_time_limit=90
):
    employees = (
        active_employees
        .sort_values("employee_id")
        .reset_index(drop=True)
        .copy()
    )

    preferences = week_preferences.copy()

    req = prepare_shift_requirements(
        shift_requirements, branches
    )

    if len(preferences) != len(employees):
        raise ValueError(
            "The number of weekly submissions does not match active employees."
        )

    # Total staffing demand by shift type.
    demand = {
        shift: 0 for shift in SHIFT_ORDER
    }

    for shift in SHIFT_ORDER:
        demand[shift] = int(
            req.loc[
                req["shift_type"] == shift,
                "required_employees"
            ].sum()
        )

    total_demand = sum(demand.values())

    total_contract_days = int(
        employees["work_days_per_week"].sum()
    )

    if total_demand * 7 != total_contract_days:
        raise ValueError(
            f"Capacity mismatch: shift requirements need "
            f"{total_demand * 7} employee-days, but contracts provide "
            f"{total_contract_days}."
        )

    # Consistent shift times and break duration.
    shift_times = {}
    shift_breaks = {}

    for shift in SHIFT_ORDER:
        subset = req[
            req["shift_type"] == shift
        ]

        if subset.empty:
            continue

        times = set(
            (str(r["start_time"]), str(r["end_time"]))
            for _, r in subset.iterrows()
        )

        if len(times) != 1:
            raise ValueError(
                f"{shift} shifts have inconsistent start/end times between branches."
            )

        first = subset.iloc[0]

        shift_times[shift] = (
            time_to_minutes(first["start_time"]),
            time_to_minutes(first["end_time"])
        )

        breaks = set(
            int(x) for x in subset["break_minutes"]
        )

        if len(breaks) != 1:
            raise ValueError(
                f"{shift} shifts have inconsistent break durations between branches."
            )

        shift_breaks[shift] = int(first["break_minutes"])

    for shift in SHIFT_ORDER:
        if demand[shift] > 0 and shift not in shift_times:
            raise ValueError(
                f"Missing time definition for {shift}."
            )

    # SciPy MILP optimization.
    objective, integrality, bounds, constraints, idx = (
        build_solver_constraints(
            employees,
            preferences,
            demand,
            shift_times,
            long_shift_history=long_shift_history,
            selected_week=selected_week
        )
    )

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(solver_time_limit)}
    )

    if not result.success or result.x is None:
        return {
            "feasible": False,
            "failure_type": "solver_infeasible",
            "message": (
                result.message
                or "The optimization solver did not find a feasible schedule."
            ),
            "assignments": pd.DataFrame(),
            "assigned_positions": 0,
            "unassigned_positions": total_demand * 7,
            "solver_status": int(getattr(result, "status", -1)),
            "solver_message": str(getattr(result, "message", ""))
        }

    # Convert solution into employee/day/shift assignments.
    planned = []

    for e, (_, emp) in enumerate(employees.iterrows()):
        for d in range(7):
            for s, shift in enumerate(SHIFT_ORDER):

                if result.x[idx(e, d, s)] > 0.5:
                    planned.append({
                        "employee_id": emp["employee_id"],
                        "work_date": (
                            selected_week + timedelta(days=d)
                        ),
                        "shift_type": shift
                    })

    planned_df = pd.DataFrame(planned)

    if len(planned_df) != total_demand * 7:
        return {
            "feasible": False,
            "failure_type": "solver_infeasible",
            "message": (
                "The solver result did not match the required "
                "number of weekly positions."
            ),
            "assignments": pd.DataFrame(),
            "assigned_positions": len(planned_df),
            "unassigned_positions": (
                total_demand * 7 - len(planned_df)
            )
        }

    # Assign employees to actual branches.
    branch_rows = []

    for d in range(7):
        work_date = selected_week + timedelta(days=d)

        for shift in SHIFT_ORDER:
            employees_for_shift = sorted(
                planned_df[
                    (planned_df["work_date"] == work_date)
                    & (planned_df["shift_type"] == shift)
                ]["employee_id"].tolist()
            )

            branch_demand = (
                req[req["shift_type"] == shift]
                .sort_values("branch_id")
            )

            position = 0

            for _, requirement in branch_demand.iterrows():
                for _ in range(
                    int(requirement["required_employees"])
                ):

                    if position >= len(employees_for_shift):
                        raise ValueError(
                            f"Not enough employees for {shift} on {work_date}."
                        )

                    branch_rows.append({
                        "employee_id": employees_for_shift[position],
                        "branch_id": requirement["branch_id"],
                        "work_date": work_date,
                        "shift_type": shift,
                        "start_time": str(requirement["start_time"]),
                        "end_time": str(requirement["end_time"]),
                        "break_minutes": int(
                            requirement["break_minutes"]
                        )
                    })

                    position += 1

            if position != len(employees_for_shift):
                raise ValueError(
                    f"Unassigned {shift} employees remain on {work_date}."
                )

    assignments = pd.DataFrame(branch_rows)

    # Independent post-solve checks.
    if assignments.duplicated(
        ["employee_id", "work_date"]
    ).any():
        raise ValueError(
            "Post-check failed: an employee has more than one shift on a day."
        )

    for employee_id, group in assignments.groupby("employee_id"):
        emp = employees[
            employees["employee_id"] == employee_id
        ].iloc[0]

        pref = preferences[
            preferences["employee_id"] == employee_id
        ].iloc[0]

        if len(group) != int(emp["work_days_per_week"]):
            raise ValueError(
                f"Post-check failed: incorrect number of workdays for {employee_id}."
            )

    long_consent_violations = find_long_shift_consent_violations(
        assignments, preferences
    )
    if long_consent_violations:
        first_violation = long_consent_violations[0]
        raise ValueError(
            "Post-check failed: Long Shift without explicit Yes consent "
            f"for {first_violation['employee_id']}."
        )

    weekly_rest_problems = calculate_weekly_rest(
        assignments, employees
    )

    if weekly_rest_problems:
        return {
            "feasible": False,
            "failure_type": "weekly_rest_check_failed",
            "message": (
                "The solver found a staffing allocation, but "
                "the 35-hour weekly-rest check failed: "
                + "; ".join(weekly_rest_problems[:8])
            ),
            "assignments": pd.DataFrame(),
            "assigned_positions": len(assignments),
            "unassigned_positions": 0
        }

    return {
        "feasible": True,
        "failure_type": None,
        "message": (
            "Optimal schedule found. All implemented hard constraints passed."
        ),
        "assignments": assignments,
        "assigned_positions": len(assignments),
        "unassigned_positions": 0
    }


# ==========================================
# 7. SCHEDULE RUN AND APPROVAL FUNCTIONS
# ==========================================
def create_schedule_run(selected_week):
    response = supabase.table("schedule_runs").insert({
        "week_start_date": selected_week.isoformat(),
        "run_status": "Running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "manager_approval_status": "Not_Reviewed",
        "assigned_positions": 0,
        "unassigned_positions": 0
    }).execute()

    if not response.data:
        raise RuntimeError(
            "Supabase did not return the created schedule run."
        )

    return response.data[0]["run_id"]


def update_schedule_run(run_id, status, assigned, unassigned):
    payload = {
        "run_status": status,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "assigned_positions": int(assigned),
        "unassigned_positions": int(unassigned)
    }

    supabase.table("schedule_runs").update(
        payload
    ).eq("run_id", run_id).execute()


def persist_schedule(run_id, assignments):
    records = []

    for _, row in assignments.iterrows():
        records.append({
            "run_id": int(run_id),
            "employee_id": row["employee_id"],
            "branch_id": row["branch_id"],
            "work_date": row["work_date"].isoformat(),
            "shift_type": row["shift_type"],
            "start_time": row["start_time"],
            "end_time": row["end_time"],
            "break_minutes": int(row["break_minutes"])
        })

    if records:
        # Every schedule run is saved as immutable history.
        supabase.table("schedule_assignments").insert(
            records
        ).execute()


def approve_or_reject_run(run_id, decision, comment):
    run_response = (
        supabase.table("schedule_runs")
        .select("run_id,week_start_date,manager_approval_status")
        .eq("run_id", int(run_id))
        .limit(1)
        .execute()
    )
    run_rows = run_response.data or []
    if not run_rows:
        raise ValueError("Vybraný běh nebyl nalezen.")
    run_week = date.fromisoformat(str(run_rows[0]["week_start_date"])[:10])
    existing_approved = get_approved_run_for_week(run_week)
    if decision == "Approved" and existing_approved and int(existing_approved["run_id"]) != int(run_id):
        raise ValueError("Pro tento týden již bylo schváleno jiné rozvržení.")

    supabase.table("manager_approvals").insert({
        "run_id": int(run_id),
        "approval_status": decision,
        "manager_comment": comment or None,
        "decided_at": datetime.now(timezone.utc).isoformat()
    }).execute()

    supabase.table("schedule_runs").update({
        "manager_approval_status": decision
    }).eq("run_id", int(run_id)).execute()



def get_approved_run_for_week(week):
    """Return the approved run for a week, if one exists."""
    response = (
        supabase.table("schedule_runs")
        .select("run_id,manager_approval_status")
        .eq("week_start_date", week.isoformat())
        .eq("manager_approval_status", "Approved")
        .limit(1)
        .execute()
    )
    rows = response.data or []
    return rows[0] if rows else None


def render_schedule_grid(assignments, branches_df):
    """Render a compact weekly matrix: days/shift rows by branch columns."""
    if assignments is None or assignments.empty:
        st.info("Pro toto období není k dispozici žádné přiřazení.")
        return

    data = assignments.copy()
    data["work_date"] = pd.to_datetime(data["work_date"], errors="coerce").dt.date
    data = data.dropna(subset=["work_date"])

    branch_ids = sorted(data["branch_id"].dropna().unique().tolist(), key=lambda x: str(x))
    branch_labels = {}
    if branches_df is not None and not branches_df.empty:
        id_col = "branch_id" if "branch_id" in branches_df.columns else None
        name_col = next((c for c in ("branch_name", "name", "branch") if c in branches_df.columns), None)
        if id_col and name_col:
            branch_labels = {
                row[id_col]: f"{row[id_col]} · {row[name_col]}"
                for _, row in branches_df.iterrows()
            }

    weekday_names = [
        "Pondělí", "Úterý", "Středa", "Čtvrtek",
        "Pátek", "Sobota", "Neděle"
    ]
    shift_names = {
        "Morning": "Ranní",
        "Evening": "Večerní",
        "Long": "Dlouhá"
    }

    rows = []
    for day_offset in range(7):
        day = data["work_date"].min() + timedelta(days=day_offset)
        day_rows = data[data["work_date"] == day]
        for shift in ("Morning", "Evening", "Long"):
            row = {
                "Den": f"{weekday_names[day.weekday()]} {day:%d.%m.}",
                "Směna": shift_names[shift]
            }
            for branch_id in branch_ids:
                cell = day_rows[
                    (day_rows["branch_id"] == branch_id)
                    & (day_rows["shift_type"] == shift)
                ]
                entries = []
                for _, assignment in cell.iterrows():
                    entries.append(
                        f'{assignment["employee_id"]} '
                        f'({str(assignment["start_time"])[:5]}–{str(assignment["end_time"])[:5]})'
                    )
                row[branch_labels.get(branch_id, str(branch_id))] = "\n".join(entries) if entries else "—"
            rows.append(row)

    grid = pd.DataFrame(rows)
    st.dataframe(
        grid,
        use_container_width=True,
        hide_index=True,
        height=min(900, 110 + len(grid) * 43),
        column_config={
            "Den": st.column_config.TextColumn("Den", width="small"),
            "Směna": st.column_config.TextColumn("Směna", width="small")
        }
    )

    excel_buffer = io.BytesIO()
    try:
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            grid.to_excel(writer, index=False, sheet_name="Týdenní rozpis")
            worksheet = writer.sheets["Týdenní rozpis"]
            from openpyxl.styles import Alignment, Border, Side, Font
            thin = Side(style="thin", color="000000")
            for row in worksheet.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(
                        horizontal="center", vertical="center", wrap_text=True
                    )
                    cell.border = Border(
                        left=thin, right=thin, top=thin, bottom=thin
                    )
                    cell.font = Font(name="Arial", size=10, bold=(cell.row == 1))
            worksheet.freeze_panes = "C2"
            worksheet.column_dimensions["A"].width = 18
            worksheet.column_dimensions["B"].width = 14
            for col_idx in range(3, len(grid.columns) + 1):
                worksheet.column_dimensions[
                    worksheet.cell(row=1, column=col_idx).column_letter
                ].width = 22
            for row_idx in range(2, len(grid) + 2):
                worksheet.row_dimensions[row_idx].height = 34

        st.download_button(
            "Stáhnout rozpis v Excelu",
            data=excel_buffer.getvalue(),
            file_name=f"rozpis_{data['work_date'].min().isoformat()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    except ImportError:
        st.warning(
            "Pro export do Excelu chybí knihovna openpyxl. "
            "Do requirements.txt přidejte řádek: openpyxl"
        )
        csv_data = grid.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "Stáhnout rozpis jako CSV",
            data=csv_data,
            file_name=f"rozpis_{data['work_date'].min().isoformat()}.csv",
            mime="text/csv"
        )

    with st.expander("Souhrn odpracovaných hodin zaměstnanců"):
        summary = data.copy()
        def net_hours(row):
            start = time_to_minutes(row["start_time"])
            end = time_to_minutes(row["end_time"])
            if end <= start:
                end += 24 * 60
            return max(0, end - start - int(row.get("break_minutes", 0))) / 60
        summary["Čisté hodiny"] = summary.apply(net_hours, axis=1)
        hours = (
            summary.groupby("employee_id", as_index=False)["Čisté hodiny"]
            .sum()
            .sort_values("employee_id")
        )
        hours["Čisté hodiny"] = hours["Čisté hodiny"].round(2)
        st.dataframe(hours, use_container_width=True, hide_index=True)


# ==========================================
# 8. PAGE ROUTING
# ==========================================
page = st.query_params.get("page", "dashboard")

if page == "employee":
    employee_form()
    st.stop()


# ==========================================
# 9. MANAGER DASHBOARD
# ==========================================
st.title("📅 Plánovač směn s AI")
st.subheader("Manažerský přehled")

apply_light_theme()

# The manager interface is intentionally Czech-only.
is_czech = True

tab_labels = ["Přehled", "Zaměstnanci a dostupnost", "Správa směn"]

# ==========================================
# 9.1. GEMINI API CONNECTION TEST
# ==========================================
with st.expander("Test připojení Gemini AI"):
    st.write(
        "Ověřte, zda je rozhraní Gemini API připojeno."
    )

    if st.button("Otestovat připojení Gemini"):
        try:
            with st.spinner("Připojování ke Gemini..."):
                answer = test_gemini_connection()

            st.success(
                "Gemini API je úspěšně připojeno!"
            )

            st.write("Odpověď Gemini:")
            st.write(answer)

        except Exception as e:
            st.error("Připojení ke Gemini API se nezdařilo.")
            st.error(str(e))

# ==========================================
# 9.2. LOAD DATABASE TABLES
# ==========================================
try:
    employees = load_table("employees")
    branches = load_table("branches")
    shift_requirements = load_table("shift_requirements")
    company_rules = load_table("company_rules")

except Exception as e:
    st.error("Nepodařilo se načíst tabulky z databáze.")
    st.exception(e)
    st.stop()


st.divider()
st.header("Týdenní plánování směn" if is_czech else "Weekly Schedule Management")

selected_week = st.date_input(
    "Vyberte týden (pondělí)" if is_czech else "Select week (Monday)",
    value=get_monday(),
    key="manager_week"
)

if selected_week.weekday() != 0:
    st.warning("Vyberte prosím pondělí.")
    st.stop()

prague_tz = ZoneInfo("Europe/Prague")
now_prague = datetime.now(prague_tz)
current_monday = now_prague.date() - timedelta(days=now_prague.weekday())
submission_deadline = datetime.combine(
    selected_week - timedelta(days=3), time(12, 0), tzinfo=prague_tz
)
week_is_past = selected_week < current_monday
week_is_locked_by_deadline = now_prague >= submission_deadline


# ==========================================
# 9.3. LOAD WEEKLY PREFERENCES
# ==========================================
try:
    preferences = load_table("weekly_preferences")

except Exception as e:
    st.error("Nepodařilo se načíst týdenní preference.")
    st.exception(e)
    st.stop()


if not preferences.empty:
    preferences["week_start_date"] = pd.to_datetime(
        preferences["week_start_date"]
    ).dt.date

    week_preferences = preferences[
        preferences["week_start_date"] == selected_week
    ].copy()

else:
    week_preferences = pd.DataFrame()


active_employees = employees[
    employees["employment_status"] == "Active"
].copy()


if not week_preferences.empty:
    week_preferences = week_preferences.drop_duplicates(
        subset=["employee_id"],
        keep="last"
    )

    weekly_view = active_employees.merge(
        week_preferences[
            [
                "employee_id",
                "required_days_off",
                "preferred_shift",
                "long_shift_consent",
                "submission_status",
                "comment",
                "submitted_at"
            ]
        ],
        on="employee_id",
        how="left"
    )

else:
    weekly_view = active_employees.copy()

    for column in [
        "required_days_off",
        "preferred_shift",
        "long_shift_consent",
        "submission_status",
        "comment",
        "submitted_at"
    ]:
        weekly_view[column] = None


weekly_view["submission_status"] = (
    weekly_view["submission_status"].fillna("Missing")
)

weekly_view["required_days_off"] = (
    weekly_view["required_days_off"].apply(
        lambda x: ", ".join(map(str, x))
        if isinstance(x, list) else "—"
    )
)

for column in [
    "preferred_shift",
    "long_shift_consent",
    "comment",
    "submitted_at"
]:
    weekly_view[column] = weekly_view[column].fillna("—")


total_employees = len(active_employees)

received_count = int(
    (weekly_view["submission_status"] == "Received").sum()
)

missing_count = total_employees - received_count

try:
    approved_week_run = get_approved_run_for_week(selected_week)
except Exception:
    approved_week_run = None

week_is_approved = approved_week_run is not None
week_is_read_only = week_is_past or week_is_approved

dashboard_tab, employees_tab, schedule_tab = st.tabs(tab_labels)

with dashboard_tab:
    st.subheader("Přehled" if is_czech else "Weekly Overview")
    st.write(
        (f"Týden začínající: {selected_week}" if is_czech
         else f"Týden začínající: {selected_week}")
    )

    current_validation = st.session_state.get("validation_result")
    validation_matches_week = bool(
        current_validation
        and current_validation.get("week") == selected_week.isoformat()
    )
    validation_issue_count = (
        len(current_validation.get("issues", []))
        if validation_matches_week else None
    )
    status_col1, status_col2 = st.columns(2)
    if validation_matches_week and validation_issue_count == 0:
        status_col1.success("Připraveno k plánování" if is_czech else "Ready for scheduling")
    elif validation_matches_week:
        status_col1.warning(
            f"Počet problémů: {validation_issue_count}" if is_czech
            else f"Počet problémů při kontrole: {validation_issue_count}"
        )
    else:
        status_col1.info("Kontrola zatím nebyla spuštěna" if is_czech else "Validation not run yet")
    status_col2.metric(
        "Dokončení žádostí" if is_czech else "Submission completion",
        f"{received_count}/{total_employees}"
    )
    if total_employees:
        st.progress(received_count / total_employees)

    st.markdown(
        '<a href="?page=employee" target="_blank" '
        'style="display:inline-block;padding:10px 16px;border-radius:9px;'
        'background:#2563EB;color:white !important;text-decoration:none;font-weight:600;">'
        + ("Otevřít formulář dostupnosti zaměstnance" if is_czech else "Open Employee Availability Form")
        + '</a>',
        unsafe_allow_html=True
    )

    st.divider()
    st.header("Přehled odevzdání za týden" if is_czech else "Weekly Submission Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Aktivní zaměstnanci" if is_czech else "Active Employees", total_employees)
    c2.metric("Odevzdáno" if is_czech else "Received Submissions", received_count)
    c3.metric("Chybějící odevzdání" if is_czech else "Missing Submissions", missing_count)

    with st.expander(
        "Nastavení provozu" if is_czech else "Operational Settings",
        expanded=False
    ):
        st.caption(
            "Pobočky, požadavky na směny a firemní pravidla."
            if is_czech else
            "Branches, shift staffing requirements and company rules."
        )

        st.subheader("Pobočky" if is_czech else "Branches")

        st.dataframe(
            branches,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Požadavky na směny" if is_czech else "Shift Requirements")

        st.dataframe(
            shift_requirements,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Firemní pravidla" if is_czech else "Company Rules")

        st.dataframe(
            company_rules,
            use_container_width=True,
            hide_index=True
        )

with employees_tab:
    st.subheader("Zaměstnanci a dostupnost" if is_czech else "Employees & Availability")

    st.subheader("Zaměstnanci" if is_czech else "Employees")

    st.dataframe(
        employees,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Týdenní preference zaměstnanců" if is_czech else "Weekly Employee Preferences")

    st.write(f"Týden začínající: {selected_week}")

    st.dataframe(
        weekly_view[
            [
                "employee_id",
                "work_days_per_week",
                "days_off_per_week",
                "required_days_off",
                "preferred_shift",
                "long_shift_consent",
                "submission_status",
                "comment"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Zaměstnanci bez odevzdání" if is_czech else "Employees with Missing Submissions")

    missing_employees = weekly_view[
        weekly_view["submission_status"] == "Missing"
    ]

    if missing_employees.empty:
        st.success(
            "Všichni zaměstnanci odevzdali své preference."
        )

    else:
        st.dataframe(
            missing_employees[
                [
                    "employee_id",
                    "work_days_per_week",
                    "days_off_per_week"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

with schedule_tab:
    st.subheader("Správa směn")

    if week_is_approved:
        st.success(
            f"Týden je uzamčen — schválený běh {approved_week_run['run_id']} je pouze pro čtení."
        )
    elif week_is_past:
        st.info("Minulý týden je uzamčen a pouze pro čtení.")
    elif week_is_locked_by_deadline:
        st.caption("Termín pro odevzdání preferencí uplynul; formulář zaměstnanců je uzamčen.")

    # 1. Weekly data validation
    st.subheader("1. Kontrola týdenních údajů")
    st.caption(f"Týden od {selected_week.strftime('%d.%m.%Y')}")

    if st.button("Spustit kontrolu", type="primary", disabled=week_is_read_only, key="run_week_validation"):
        validation_issues = validate_week_data(active_employees, week_preferences)
        st.session_state["validation_result"] = {
            "week": selected_week.isoformat(),
            "issues": validation_issues
        }
        st.session_state.pop("ai_conflict_analysis", None)
        st.session_state.pop("ai_planning_assistant", None)
        try:
            sync_result = save_validation_issues(validation_issues, selected_week)
            st.session_state["validation_save_status"] = {
                "week": selected_week.isoformat(),
                "saved_count": sync_result["saved_count"],
                "resolved_count": sync_result["resolved_count"],
                "error": None
            }
        except Exception as e:
            st.session_state["validation_save_status"] = {
                "week": selected_week.isoformat(),
                "saved_count": 0,
                "resolved_count": 0,
                "error": str(e)
            }

    validation = st.session_state.get("validation_result")
    validation_matches_week = bool(validation and validation.get("week") == selected_week.isoformat())
    issues = validation.get("issues", []) if validation_matches_week else []
    validation_ready = bool(validation_matches_week and not issues and not week_is_read_only)

    if validation_matches_week:
        if issues:
            st.error("Kontrola neúspěšná — plánování je zablokováno.")

            # Compact, actionable issue summary based on actual validation data.
            issue_groups = {}
            for issue in issues:
                issue_type = str(issue.get("issue_type", "UNKNOWN"))
                group = issue_groups.setdefault(issue_type, {
                    "severity": str(issue.get("severity", "Neznámá")),
                    "description": str(issue.get("description", "Bez popisu")),
                    "action": str(issue.get("recommended_action", "Zkontrolovat záznam.")),
                    "employees": []
                })
                employee_id = issue.get("employee_id")
                if employee_id is not None and str(employee_id) not in group["employees"]:
                    group["employees"].append(str(employee_id))

            critical_count = sum(
                1 for issue in issues
                if str(issue.get("severity", "")).lower() == "critical"
            )
            st.markdown(
                f'<div style="background:linear-gradient(90deg,#FFF1F2,#FFF7ED);'
                f'border:1px solid #FDA4AF;border-left:7px solid #E11D48;'
                f'border-radius:14px;padding:14px 18px;margin:10px 0 16px 0;">'
                f'<div style="font-size:1.15rem;font-weight:700;color:#9F1239;">'
                f'{len(issues)} problémů <span style="color:#64748B;font-weight:400;">|</span> '
                f'{critical_count} kritických</div>'
                f'<div style="color:#881337;margin-top:4px;">Generování je do vyřešení problémů zablokováno.</div>'
                f'</div>',
                unsafe_allow_html=True
            )
            # Překlad známých validačních typů do češtiny; interní kódy zůstávají v databázi beze změny.
            issue_text_cs = {
                "INVALID_CONTRACT": ("Údaje o úvazku nesouhlasí", "Zkontrolujte počet pracovních dnů a dnů volna v údajích zaměstnance."),
                "MISSING_SUBMISSION": ("Chybí týdenní preference", "Požádejte zaměstnance o vyplnění formuláře."),
                "INVALID_SUBMISSION_STATUS": ("Žádost není potvrzena", "Zkontrolujte stav odevzdání žádosti."),
                "INVALID_DAYS_OFF": ("Chybí dny volna nebo mají chybný formát", "Požádejte zaměstnance o opětovné zadání dnů volna."),
                "WRONG_DAYS_OFF_COUNT": ("Nesouhlasí počet dnů volna s úvazkem", "Požádejte zaměstnance o výběr správného počtu dnů volna."),
                "DUPLICATE_DAYS": ("Stejný den volna je uveden vícekrát", "Opravte výběr dnů volna."),
                "INVALID_WEEKDAY": ("Je uveden neplatný den v týdnu", "Použijte platné názvy dnů v týdnu."),
                "INVALID_SHIFT_PREFERENCE": ("Chybí platná preference směny", "Požádejte zaměstnance o výběr platné preference směny."),
                "INVALID_LONG_SHIFT_CONSENT": ("Chybí platné vyjádření k dlouhé směně", "Požádejte zaměstnance o potvrzení Ano nebo Ne."),
                "UNKNOWN_LONG_SHIFT_CONSENT": ("Není potvrzen souhlas s dlouhou směnou", "Požádejte zaměstnance o výběr Ano nebo Ne."),
            }
            severity_cs = {"Critical": "Kritická", "Warning": "Upozornění", "Info": "Informace"}
            issue_rows = []
            for issue_type, group in issue_groups.items():
                title, action = issue_text_cs.get(
                    issue_type,
                    (group["description"], group["action"])
                )
                issue_rows.append({
                    "Problém": title,
                    "Závažnost": severity_cs.get(group["severity"], group["severity"]),
                    "Počet": len(group["employees"]),
                    "Zaměstnanci": ", ".join(group["employees"]) or "—",
                    "Doporučený krok": action
                })
            st.dataframe(
                pd.DataFrame(issue_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Počet": st.column_config.NumberColumn("Počet", format="%d"),
                    "Zaměstnanci": st.column_config.TextColumn("Dotčení zaměstnanci", width="medium"),
                    "Doporučený krok": st.column_config.TextColumn("Doporučený krok", width="large"),
                }
            )

            if st.button("Požádat AI o analýzu možností", key="run_ai_conflict_analysis", type="secondary"):
                try:
                    scenario_result = {
                        "status": "not_run",
                        "reason": "V datech jsou další validační problémy; nejprve je nutné je opravit."
                    }
                    issue_types = {str(item.get("issue_type", "")) for item in issues}
                    if issue_types == {"UNKNOWN_LONG_SHIFT_CONSENT"} and "long_shift_consent" in week_preferences.columns:
                        try:
                            scenario_result = run_consent_scenario_sweep(
                                active_employees,
                                week_preferences,
                                shift_requirements,
                                branches,
                                selected_week,
                                long_shift_history=load_long_shift_history(selected_week),
                                solver_time_limit=2.0
                            )
                        except Exception as scenario_error:
                            scenario_result = {
                                "status": "test_error",
                                "reason": str(scenario_error)[:500]
                            }
                    with st.spinner("AI vyhodnocuje souhrn ověřených scénářů…"):
                        report = generate_ai_conflict_analysis(
                            issues, selected_week, scenario_result=scenario_result
                        )
                    st.session_state["ai_conflict_analysis"] = {"week": selected_week.isoformat(), "report": report, "scenario": scenario_result, "error": None}
                except Exception as e:
                    st.session_state["ai_conflict_analysis"] = {"week": selected_week.isoformat(), "report": None, "error": str(e)}
            ai_result = st.session_state.get("ai_conflict_analysis", {})
            if ai_result.get("week") == selected_week.isoformat():
                if ai_result.get("error"):
                    st.error("AI rozbor se nepodařilo dokončit.")
                elif ai_result.get("report"):
                    scenario_data = ai_result.get("scenario", {})
                    if scenario_data.get("status") == "completed":
                        st.markdown("### Výsledek testu scénářů")
                        summary_rows = scenario_data.get("summary", [])
                        unknown_count = int(scenario_data.get("unknown_count", 0))
                        tested = int(scenario_data.get("tested_combinations", sum(r.get("total", 0) for r in summary_rows)))
                        feasible_total = sum(int(r.get("feasible", 0)) for r in summary_rows)
                        infeasible_total = sum(int(r.get("infeasible", 0)) for r in summary_rows)
                        unknown_total = sum(int(r.get("unknown", 0)) for r in summary_rows)
                        min_yes = scenario_data.get("minimum_yes_with_any_feasible")
                        guaranteed = scenario_data.get("guaranteed_yes_threshold")

                        metric_cols = st.columns(3)
                        metric_cols[0].metric("Ověřené kombinace", f"{tested} / {2 ** unknown_count}")
                        metric_cols[1].metric("Nalezená řešení", feasible_total)
                        metric_cols[2].metric("Nejasné výsledky", unknown_total)

                        if feasible_total > 0:
                            st.success(
                                f"Alespoň jedno proveditelné řešení bylo nalezeno při "
                                f"{min_yes} souhlasech z {unknown_count}."
                            )
                        elif unknown_total > 0:
                            st.warning(
                                "Zatím nebylo potvrzeno žádné proveditelné řešení. "
                                f"U {unknown_total} kombinací ale solver nedal jednoznačný výsledek; "
                                "nelze je proto označit za neproveditelné."
                            )
                        else:
                            st.error(
                                f"V žádné z {tested} otestovaných kombinací nebyl nalezen proveditelný rozvrh. "
                                "Samotný počet souhlasů tedy nestačí — záleží také na tom, kteří konkrétní "
                                "zaměstnanci souhlasí."
                            )

                        st.markdown("#### Výsledky podle počtu odpovědí Ano")
                        st.caption(
                            "Každý sloupec představuje počet různých kombinací odpovědí. "
                            "Barvy a počty jsou rozdělené podle výsledku MILP."
                        )

                        chart_rows = []
                        for item in summary_rows:
                            chart_rows.append({
                                "Počet souhlasů Ano": str(item["yes_count"]),
                                "Proveditelné": int(item["feasible"]),
                                "Neproveditelné": int(item["infeasible"]),
                                "Neurčené": int(item["unknown"])
                            })
                        if chart_rows:
                            chart_df = pd.DataFrame(chart_rows).set_index("Počet souhlasů Ano")
                            # Keep chart API compatible with older Streamlit Cloud versions.
                            # The previous color/stack/use_container_width arguments caused a runtime error.
                            st.bar_chart(chart_df)

                        st.markdown("#### Přesné počty podle počtu souhlasů")
                        detail_df = pd.DataFrame([
                            {
                                "Souhlasy Ano": f'{r["yes_count"]} z {unknown_count}',
                                "Proveditelné kombinace": f'{r["feasible"]} z {r["total"]}',
                                "Neproveditelné kombinace": r["infeasible"],
                                "Neznámé výsledky": r["unknown"]
                            }
                            for r in summary_rows
                        ])
                        st.dataframe(detail_df, use_container_width=True, hide_index=True)

                        if min_yes is not None:
                            st.info(
                                f"Nejmenší počet souhlasů, při kterém byla nalezena alespoň jedna možnost: "
                                f"{min_yes} z {unknown_count}. Neznamená to, že libovolná skupina "
                                f"{min_yes} zaměstnanců zajistí proveditelný rozvrh."
                            )
                        if guaranteed is not None:
                            st.info(
                                f"Od {guaranteed} souhlasů byly proveditelné všechny otestované kombinace "
                                "s tímto počtem i vyšším."
                            )
                        elif feasible_total > 0:
                            st.caption(
                                "Není potvrzen počet souhlasů, od kterého by fungovaly úplně všechny kombinace."
                            )

                        # Employee IDs come from the actual validation issue records.
                        unknown_employee_ids = sorted({
                            str(item.get("employee_id"))
                            for item in issues
                            if str(item.get("issue_type", "")) == "UNKNOWN_LONG_SHIFT_CONSENT"
                            and item.get("employee_id") not in (None, "")
                        })

                        # Manager-facing action summary: translate solver results into a clear next step.
                        if feasible_total == 0 and unknown_total == 0:
                            st.error(
                                "Co to znamená: žádná z otestovaných kombinací nevedla k platnému rozvrhu. "
                                "Ani hypotetické Ano od všech pěti zaměstnanců samo o sobě problém nevyřešilo."
                            )
                            st.markdown("**Co má udělat manažer teď:**")
                            st.markdown(
                                "1. Zjistit skutečnou odpověď každého z pěti zaměstnanců: "
                                + ", ".join(unknown_employee_ids)
                                + ".\n"
                                "2. Zapsat odpovědi do formuláře a spustit kontrolu znovu.\n"
                                "3. Pokud plánování zůstane zablokované, řešit další omezení "
                                "(kapacitu směn, smluvní pracovní dny, povinné volno a odpočinek)."
                            )
                            st.warning(
                                "Důležité: není správné požadovat souhlas od všech pěti jako podmínku úspěchu. "
                                "Test ukázal, že samotný počet souhlasů nestačí; je nutné zjistit skutečné odpovědi "
                                "a následně diagnostikovat další příčiny."
                            )
                        elif feasible_total > 0:
                            st.success(
                                "Co to znamená: alespoň jedna kombinace odpovědí umožnila sestavit rozvrh. "
                                "Níže uvedený minimální počet není zárukou pro libovolnou skupinu zaměstnanců."
                            )
                        elif unknown_total > 0:
                            st.warning(
                                "Co to znamená: výsledek zatím není jistý. Část kombinací solver nestihl "
                                "vyhodnotit, proto z nich nelze vyvozovat, kolik souhlasů bude stačit."
                            )

                    elif scenario_data.get("status") in ("not_run", "test_error"):
                        st.info(scenario_data.get("reason", "Scénářový test nebyl proveden."))
                    with st.expander("Podrobná analýza AI", expanded=False):
                        st.markdown(ai_result["report"])
        else:
            st.success("Kontrola úspěšná — můžete generovat rozvrh.")
    elif not week_is_read_only:
        st.caption("Spusťte kontrolu, abyste mohli pokračovat ke generování.")

    # 2. Schedule generation and alternatives
    st.subheader("2. Generování rozvrhu")

    try:
        runs_response = (
            supabase.table("schedule_runs")
            .select("*")
            .eq("week_start_date", selected_week.isoformat())
            .order("run_id", desc=True)
            .execute()
        )
        runs = pd.DataFrame(runs_response.data or [])
    except Exception:
        runs = pd.DataFrame()
        st.error("Nepodařilo se načíst historii generování.")

    feasible_runs = (
        runs[runs["run_status"] == "Feasible"].copy()
        if not runs.empty and "run_status" in runs.columns
        else pd.DataFrame()
    )
    if not feasible_runs.empty:
        feasible_runs = feasible_runs.sort_values("run_id", ascending=False)
    variant_count = len(feasible_runs)
    can_generate_more = variant_count < 3

    if variant_count > 0 and can_generate_more:
        st.info(f"Pro tento týden už existuje {variant_count} úspěšná varianta. Můžete vytvořit alternativu ({3 - variant_count} zbývá).")

    if validation_ready and can_generate_more:
        if st.button("Vygenerovat rozvrh" if variant_count == 0 else "Vygenerovat alternativu", type="primary", key="generate_weekly_schedule"):
            run_id = None
            st.session_state.pop("ai_planning_assistant", None)
            try:
                run_id = create_schedule_run(selected_week)
                with st.spinner("Generuji rozvrh…"):
                    long_shift_history = load_long_shift_history(selected_week)
                    outcome = run_scheduling_algorithm(
                        active_employees, week_preferences, shift_requirements,
                        branches, selected_week, long_shift_history=long_shift_history
                    )
                if outcome["feasible"]:
                    persist_schedule(run_id, outcome["assignments"])
                    update_schedule_run(run_id, "Feasible", outcome["assigned_positions"], outcome["unassigned_positions"])
                    st.session_state["last_schedule_run_id"] = int(run_id)
                    st.session_state["last_schedule_attempt"] = {
                        "week": selected_week.isoformat(), "status": "Feasible",
                        "failure_type": None, "outcome": outcome
                    }
                else:
                    update_schedule_run(run_id, "Infeasible", outcome["assigned_positions"], outcome["unassigned_positions"])
                    st.session_state["last_schedule_run_id"] = int(run_id)
                    st.session_state["last_schedule_attempt"] = {
                        "week": selected_week.isoformat(), "status": "Infeasible",
                        "failure_type": outcome.get("failure_type", "solver_infeasible"),
                        "outcome": outcome
                    }
                st.session_state["last_schedule_message"] = outcome.get("message", "")
                st.rerun()
            except Exception as e:
                if run_id is not None:
                    try:
                        update_schedule_run(run_id, "Failed", 0, 0)
                    except Exception:
                        pass
                st.session_state["last_schedule_attempt"] = {
                    "week": selected_week.isoformat(), "status": "Failed",
                    "failure_type": "execution_error",
                    "outcome": {"feasible": False, "message": "Spuštění plánování se nezdařilo.", "assigned_positions": 0, "unassigned_positions": 0}
                }
                st.error("Generování se nezdařilo. Rozvrh nebyl schválen.")

    elif validation_ready and variant_count >= 3:
        st.caption("Vytvořeny jsou všechny 3 povolené varianty pro tento týden.")
    elif not validation_ready:
        st.caption("Generování se odemkne po úspěšné kontrole týdenních údajů.")

    last_attempt = st.session_state.get("last_schedule_attempt", {})
    if last_attempt.get("week") == selected_week.isoformat():
        if last_attempt.get("status") == "Feasible":
            st.success("Rozvrh úspěšně vytvořen. Níže zobrazíte rozpis a můžete jej zkontrolovat.")
        elif last_attempt.get("status") in ("Infeasible", "Failed"):
            st.error("Platný rozvrh se nepodařilo vytvořit.")
            if st.button("Požádat AI o rozbor problému", key="run_ai_planning_assistant", type="secondary"):
                try:
                    with st.spinner("AI analyzuje výsledek generování…"):
                        report = generate_ai_planning_assistant(
                            active_employees=active_employees,
                            week_preferences=week_preferences,
                            shift_requirements=shift_requirements,
                            outcome=last_attempt.get("outcome", {}),
                            selected_week=selected_week,
                            failure_type=last_attempt.get("failure_type", "solver_infeasible")
                        )
                    st.session_state["ai_planning_assistant"] = {"week": selected_week.isoformat(), "report": report, "error": None}
                except Exception as e:
                    st.session_state["ai_planning_assistant"] = {"week": selected_week.isoformat(), "report": None, "error": str(e)}
            planning_result = st.session_state.get("ai_planning_assistant", {})
            if planning_result.get("week") == selected_week.isoformat():
                if planning_result.get("error"):
                    st.error("AI rozbor se nepodařilo dokončit.")
                elif planning_result.get("report"):
                    with st.container(border=True):
                        st.markdown(planning_result["report"])

    # Schedule history and selected variant
    if not runs.empty:
        with st.expander("Historie variant", expanded=False):
            cols = [c for c in ("run_id", "run_status", "manager_approval_status", "assigned_positions", "unassigned_positions", "completed_at") if c in runs.columns]
            st.dataframe(runs[cols], use_container_width=True, hide_index=True)

    if not feasible_runs.empty:
        run_ids = feasible_runs["run_id"].astype(int).tolist()
        selected_run_id = st.selectbox("Zobrazit variantu", run_ids, index=0, format_func=lambda value: f"Varianta {run_ids.index(value)+1} · běh {value}", key="view_schedule_run")
        try:
            assignment_response = supabase.table("schedule_assignments").select("*").eq("run_id", int(selected_run_id)).order("work_date").execute()
            schedule_df = pd.DataFrame(assignment_response.data or [])
            if not schedule_df.empty:
                display_df = schedule_df.copy()
                display_df["work_date"] = pd.to_datetime(display_df["work_date"]).dt.date
                st.subheader("Týdenní rozpis")
                render_schedule_grid(display_df, branches)

                selected_run = feasible_runs[feasible_runs["run_id"].astype(int) == int(selected_run_id)].iloc[0]
                if selected_run.get("manager_approval_status") == "Not_Reviewed" and not week_is_read_only:
                    manager_comment = st.text_area("Komentář manažera (nepovinný)", key=f"approval_comment_{selected_run_id}")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        if st.button("Schválit rozvrh", type="primary", key=f"approve_{selected_run_id}"):
                            try:
                                approve_or_reject_run(selected_run_id, "Approved", manager_comment)
                                st.success("Rozvrh byl schválen.")
                                st.rerun()
                            except Exception:
                                st.error("Schválení se nepodařilo uložit.")
                    with col_b:
                        if st.button("Zamítnout rozvrh", key=f"reject_{selected_run_id}"):
                            try:
                                approve_or_reject_run(selected_run_id, "Rejected", manager_comment)
                                st.warning("Rozvrh byl zamítnut.")
                                st.rerun()
                            except Exception:
                                st.error("Zamítnutí se nepodařilo uložit.")
                else:
                    st.caption(f"Stav schválení: {selected_run.get('manager_approval_status', 'Nezaznamenáno')}")
        except Exception:
            st.error("Vybraný rozvrh se nepodařilo načíst.")

    # 3. Compare successful alternatives with AI only when there are at least two.
    if len(feasible_runs) >= 2:
        st.subheader("3. Porovnání variant")
        if st.button("Porovnat varianty pomocí AI", type="primary", key="run_ai_decision_support"):
            try:
                comparison_metrics = []
                assignments_by_run = {}
                for _, run in feasible_runs.head(3).iterrows():
                    rid = int(run["run_id"])
                    assignment_response = supabase.table("schedule_assignments").select("*").eq("run_id", rid).order("work_date").execute()
                    assignments_df = pd.DataFrame(assignment_response.data or [])
                    assignments_by_run[rid] = assignments_df
                    metrics = calculate_decision_metrics(
                        run_id=rid, assignments=assignments_df,
                        active_employees=active_employees,
                        week_preferences=week_preferences,
                        shift_requirements=shift_requirements
                    )
                    metrics["manager_approval_status"] = run.get("manager_approval_status") or "Nezaznamenáno"
                    comparison_metrics.append(metrics)
                assignment_comparisons = []
                run_ids_for_compare = list(assignments_by_run.keys())
                for i in range(len(run_ids_for_compare)):
                    for j in range(i + 1, len(run_ids_for_compare)):
                        a_id, b_id = run_ids_for_compare[i], run_ids_for_compare[j]
                        assignment_comparisons.append(compare_schedule_assignments(a_id, assignments_by_run[a_id], b_id, assignments_by_run[b_id]))
                with st.spinner("AI stručně porovnává varianty…"):
                    report = generate_ai_decision_support(comparison_metrics, selected_week, assignment_comparisons)
                st.session_state["ai_decision_support"] = {
                    "week": selected_week.isoformat(), "metrics": comparison_metrics,
                    "assignment_comparisons": assignment_comparisons, "report": report, "error": None
                }
            except Exception as e:
                st.session_state["ai_decision_support"] = {
                    "week": selected_week.isoformat(), "metrics": [],
                    "report": None, "error": str(e)
                }
        decision = st.session_state.get("ai_decision_support", {})
        if decision.get("week") == selected_week.isoformat():
            if decision.get("error"):
                st.error("Porovnání AI se nepodařilo dokončit.")
            else:
                metrics = decision.get("metrics", [])
                if metrics:
                    rows = []
                    for m in metrics:
                        rows.append({
                            "Varianta": m["variant"],
                            "Kontrola omezení": "Vyhovuje" if m.get("hard_constraints_passed") else "Nevyhovuje",
                            "Pokrytí směn (%)": m["coverage_percent"],
                            "Preference splněny (%)": m["preference_match"]["match_percent"],
                            "Denní odpočinek 11 h": f'{m["daily_rest_compliance"]["employees_meeting_minimum_rest"]}/{m["daily_rest_compliance"]["employees_checked"]}',
                            "Týdenní odpočinek 35 h": f'{m["weekly_rest_compliance"]["employees_meeting_minimum_rest"]}/{m["weekly_rest_compliance"]["employees_checked"]}',
                            "Pracovní dny dle smlouvy": f'{m["contract_compliance"]["employees_meeting_exact_workdays"]}/{m["contract_compliance"]["employees_checked"]}',
                            "Požadované volno": f'{m["requested_days_off_compliance"]["employees_respecting_requested_days_off"]}/{m["requested_days_off_compliance"]["employees_checked"]}',
                            "Čisté hodiny celkem": m["total_net_hours"],
                            "Rozpětí hodin na zaměstnance": m["hours_distribution"]["range_hours_per_employee"],
                            "Long bez souhlasu": m["constraint_checks"]["long_without_explicit_consent"],
                            "Více směn Long": m["constraint_checks"]["employees_with_more_than_one_long_shift"],
                            "Více směn za den": m["constraint_checks"]["duplicate_employee_day_assignments"]
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    chart_rows = []
                    for m in metrics:
                        chart_rows.append({
                            "Varianta": m["variant"],
                            "Pokrytí směn (%)": m["coverage_percent"] or 0,
                            "Preference splněny (%)": m["preference_match"]["match_percent"] or 0,
                            "Denní odpočinek (%)": (m["daily_rest_compliance"]["employees_meeting_minimum_rest"] / m["daily_rest_compliance"]["employees_checked"] * 100) if m["daily_rest_compliance"]["employees_checked"] else 0,
                            "Týdenní odpočinek (%)": (m["weekly_rest_compliance"]["employees_meeting_minimum_rest"] / m["weekly_rest_compliance"]["employees_checked"] * 100) if m["weekly_rest_compliance"]["employees_checked"] else 0
                        })
                    chart_df = pd.DataFrame(chart_rows).set_index("Varianta")
                    st.bar_chart(chart_df)
                    noncompliant = [m["variant"] for m in metrics if not m.get("hard_constraints_passed")]
                    if noncompliant:
                        st.warning("Některé varianty neprošly všemi kontrolami tvrdých omezení: " + ", ".join(noncompliant) + ". Nevybírejte je jako plně přípustné.")
                    if decision.get("report"):
                        with st.container(border=True):
                            st.markdown(decision["report"])
                    with st.expander("Další ukazatele a rozdíly v přiřazení"):
                        for m in metrics:
                            st.markdown(f"**{m['variant']}** — směny: {m['shift_counts']}; hodiny podle směny: {m['net_hours_by_shift']}")
                        for comp in decision.get("assignment_comparisons", []):
                            st.write(comp)
    elif len(feasible_runs) == 1:
        st.caption("Porovnání AI bude dostupné po vytvoření druhé varianty.")

# ==========================================
# 10. FOOTER
# ==========================================
st.divider()
st.caption("Plánovač směn s AI | Manažerský přehled")
