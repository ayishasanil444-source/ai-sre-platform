
from typing import Dict, List, Any, Optional, Union

from sqlalchemy.orm import Session

from backend.models import (
    Incident,
    IncidentFeature,
    HistoricalInvestigationFeature,
)


# --------------------------------------------------
# 1. RETRIEVE INCIDENT DETAILS
# --------------------------------------------------

def get_incident_details(
    db: Session,
    incident_db_id: int
):
    """
    Retrieve incident details from the database.
    """

    incident = (
        db.query(Incident)
        .filter(Incident.id == incident_db_id)
        .first()
    )

    return incident


# --------------------------------------------------
# 2. RETRIEVE INCIDENT FEATURE MEASUREMENTS
# --------------------------------------------------

def get_incident_features(
    db: Session,
    incident_db_id: int
):
    """
    Retrieve all feature measurements associated with an incident.
    """

    features = (
        db.query(IncidentFeature)
        .filter(
            IncidentFeature.incident_id == incident_db_id
        )
        .all()
    )

    return features


# --------------------------------------------------
# 3. RETRIEVE HISTORICAL INVESTIGATION DATA
# --------------------------------------------------

def get_historical_features(
    db: Session,
    historical_incident_id: str
):
    """
    Retrieve historical feature investigation data.
    """

    historical_features = (
        db.query(HistoricalInvestigationFeature)
        .filter(
            HistoricalInvestigationFeature.historical_incident_id
            == historical_incident_id
        )
        .all()
    )

    return historical_features


# --------------------------------------------------
# 4. CALCULATE FEATURE DEVIATIONS
# --------------------------------------------------

def calculate_feature_deviations(
    features: List[Any],
    training_means: Union[List[float], Dict[str, float]],
    training_stds: Union[List[float], Dict[str, float]],
    feature_names: Optional[List[str]] = None
):
    """
    Calculate standardised deviations for incident features.

    Supports:
    1. List-based statistics (SMD).
    2. Dictionary-based statistics (System Metrics).
    """

    results = []

    for feature in features:

        index = feature.feature

        # Identify feature name.
        if feature_names is not None:

            if index < 0 or index >= len(feature_names):
                raise ValueError(
                    f"Invalid feature index: {index}"
                )

            feature_name = feature_names[index]

        else:
            feature_name = f"feature_{index}"

        # Retrieve training statistics.
        if isinstance(training_means, dict):

            if (
                feature_name not in training_means
                or feature_name not in training_stds
            ):
                raise ValueError(
                    f"Missing training statistics for {feature_name}"
                )

            training_mean = training_means[feature_name]
            training_std = training_stds[feature_name]

        else:

            if (
                index < 0
                or index >= len(training_means)
                or index >= len(training_stds)
            ):
                raise ValueError(
                    f"Missing training statistics for feature {index}"
                )

            training_mean = training_means[index]
            training_std = training_stds[index]

        if training_std < 0:
            raise ValueError(
                f"Negative standard deviation for {feature_name}"
            )

        # Protect against extremely small standard deviations.
        std_safeguarded = training_std < 1e-8

        if std_safeguarded:
            training_std = 1e-8

        # Calculate Z-score.
        z_score = (
            feature.feature_value - training_mean
        ) / training_std

        results.append({
            "feature_index": index,
            "feature_name": feature_name,
            "feature_value": feature.feature_value,
            "training_mean": training_mean,
            "training_std": training_std,
            "z_score": z_score,
            "absolute_deviation": abs(z_score),
            "std_safeguarded": std_safeguarded,
        })

    # Sort by highest deviation.
    results.sort(
        key=lambda item: item["absolute_deviation"],
        reverse=True
    )

    return results


# --------------------------------------------------
# 5. IDENTIFY UNUSUAL FEATURES
# --------------------------------------------------

def identify_unusual_features(
    feature_results: List[Dict[str, Any]],
    threshold: float = 2.0
):
    """
    Identify features with unusually large deviations.
    """

    unusual_features = []

    for feature in feature_results:

        if feature["absolute_deviation"] >= threshold:
            unusual_features.append(feature)

    return unusual_features


# --------------------------------------------------
# 6. DETERMINE RCA SEVERITY
# --------------------------------------------------

def determine_rca_severity(
    feature_results: List[Dict[str, Any]]
):
    """
    Determine analytical RCA severity using the
    highest absolute feature deviation.
    """

    if not feature_results:
        return "Unknown"

    highest_deviation = (
        feature_results[0]["absolute_deviation"]
    )

    if highest_deviation >= 5:
        return "Critical"

    elif highest_deviation >= 3:
        return "High"

    elif highest_deviation >= 2:
        return "Medium"

    else:
        return "Low"


# --------------------------------------------------
# 7. GENERATE EVIDENCE SUMMARY
# --------------------------------------------------

def generate_evidence_summary(
    feature_results: List[Dict[str, Any]],
    unusual_features: List[Dict[str, Any]],
    rca_severity: str
):
    """
    Generate a summary of statistical evidence.
    """

    total_features = len(feature_results)
    unusual_count = len(unusual_features)

    if feature_results:
        highest_deviation = (
            feature_results[0]["absolute_deviation"]
        )
    else:
        highest_deviation = 0

    summary = {
        "total_features_analysed": total_features,
        "unusual_features_count": unusual_count,
        "normal_features_count": (
            total_features - unusual_count
        ),
        "highest_absolute_deviation": round(
            highest_deviation, 3
        ),
        "rca_severity": rca_severity,
    }

    if unusual_count == 0:

        summary["message"] = (
            "No unusual feature deviations were detected."
        )

    else:

        summary["message"] = (
            f"{unusual_count} unusual feature(s) detected "
            f"out of {total_features} analysed."
        )

    return summary


# --------------------------------------------------
# 8. GENERATE ROOT-CAUSE HYPOTHESES
# --------------------------------------------------

def generate_root_cause_hypotheses(
    unusual_features: List[Dict[str, Any]]
):
    """
    Generate possible root-cause hypotheses using
    combinations of unusual System Metrics features.

    These are evidence-based hypotheses, not confirmed
    root causes.

    Only positively elevated measurements are used
    by the rules below.
    """

    # Convert the unusual feature list into a dictionary.
    feature_map = {
        feature["feature_name"]: feature
        for feature in unusual_features
        if feature.get("feature_name") is not None
    }

    hypotheses = []

    def is_high(feature_name: str) -> bool:
        """
        Check whether a named feature has a positive
        Z-score of at least 2.
        """

        feature = feature_map.get(feature_name)

        if feature is None:
            return False

        return feature["z_score"] >= 2.0

    def get_evidence(feature_names: List[str]):
        """
        Retrieve the actual measurements supporting
        a hypothesis.
        """

        evidence = []

        for feature_name in feature_names:

            feature = feature_map[feature_name]

            evidence.append({
                "feature_name": feature_name,
                "feature_value": feature["feature_value"],
                "z_score": round(feature["z_score"], 3),
                "absolute_deviation": round(
                    feature["absolute_deviation"], 3
                ),
            })

        return evidence

    def add_hypothesis(
        title: str,
        description: str,
        feature_names: List[str]
    ):
        """
        Add an evidence-backed hypothesis.

        Confidence is a qualitative rule-strength label,
        not a calibrated probability.
        """

        evidence = get_evidence(feature_names)

        strongest_deviation = max(
            item["absolute_deviation"]
            for item in evidence
        )

        all_strong = all(
            item["absolute_deviation"] >= 3.0
            for item in evidence
        )

        if all_strong:
            confidence = "High"
        else:
            confidence = "Moderate"

        hypotheses.append({
            "hypothesis": title,
            "description": description,
            "confidence": confidence,
            "confidence_basis": (
                "Qualitative rule-based evidence strength; "
                "not a statistically calibrated probability."
            ),
            "supporting_features": evidence,
            "evidence_count": len(evidence),
            "status": "Unconfirmed hypothesis",
        })

    # Rule 1: Sustained CPU overload.
    if (
        is_high("cpu_usage")
        and is_high("cpu_rolling_mean")
    ):

        add_hypothesis(
            title="Possible sustained CPU overload",
            description=(
                "Current CPU usage and its rolling mean "
                "are both elevated. This pattern is "
                "consistent with sustained CPU pressure."
            ),
            feature_names=[
                "cpu_usage",
                "cpu_rolling_mean",
            ]
        )

    # Rule 2: CPU spike or volatility.
    if (
        is_high("cpu_usage")
        and is_high("cpu_rolling_std")
    ):

        add_hypothesis(
            title="Possible CPU spike or workload volatility",
            description=(
                "Current CPU usage and rolling CPU "
                "variability are elevated. This may "
                "indicate an unstable or bursty workload."
            ),
            feature_names=[
                "cpu_usage",
                "cpu_rolling_std",
            ]
        )

    # Rule 3: Memory pressure.
    if (
        is_high("memory_usage")
        and is_high("memory_rolling_mean")
    ):

        add_hypothesis(
            title="Possible sustained memory pressure",
            description=(
                "Current memory usage and its rolling "
                "mean are elevated. This pattern is "
                "consistent with sustained memory pressure."
            ),
            feature_names=[
                "memory_usage",
                "memory_rolling_mean",
            ]
        )

    # Rule 4: Increased network traffic.
    if (
        is_high("network_sent_bytes_per_sec")
        and is_high("network_received_bytes_per_sec")
    ):

        add_hypothesis(
            title="Possible network traffic spike",
            description=(
                "Both incoming and outgoing network "
                "traffic are elevated. This may indicate "
                "increased network activity."
            ),
            feature_names=[
                "network_sent_bytes_per_sec",
                "network_received_bytes_per_sec",
            ]
        )

    # Rule 5: CPU pressure associated with network activity.
    network_features = []

    if is_high("network_sent_bytes_per_sec"):
        network_features.append(
            "network_sent_bytes_per_sec"
        )

    if is_high("network_received_bytes_per_sec"):
        network_features.append(
            "network_received_bytes_per_sec"
        )

    if is_high("cpu_usage") and network_features:

        add_hypothesis(
            title="Possible network-associated CPU load",
            description=(
                "CPU usage and at least one network "
                "traffic measurement are elevated. "
                "Network-related processing may be "
                "contributing to CPU pressure, but "
                "causation has not been established."
            ),
            feature_names=[
                "cpu_usage"
            ] + network_features
        )

    return hypotheses


# --------------------------------------------------
# 9. GENERATE ROOT-CAUSE HYPOTHESIS SUMMARY
# --------------------------------------------------

def generate_hypothesis_summary(
    hypotheses: List[Dict[str, Any]]
):
    """
    Generate a summary of the hypotheses identified.
    """

    if not hypotheses:

        return {
            "total_hypotheses": 0,
            "message": (
                "No supported root-cause hypotheses "
                "were identified from the available "
                "named feature evidence."
            ),
            "status": "Insufficient evidence",
        }

    high_confidence_count = sum(
        1
        for hypothesis in hypotheses
        if hypothesis["confidence"] == "High"
    )

    moderate_confidence_count = sum(
        1
        for hypothesis in hypotheses
        if hypothesis["confidence"] == "Moderate"
    )

    return {
        "total_hypotheses": len(hypotheses),
        "high_confidence_hypotheses": high_confidence_count,
        "moderate_confidence_hypotheses": (
            moderate_confidence_count
        ),
        "message": (
            f"{len(hypotheses)} possible root-cause "
            "hypothesis(es) identified."
        ),
        "status": "Hypotheses require validation",
    }
