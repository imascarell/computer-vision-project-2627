"""Start the traffic analysis from the team’s sign-classification loop."""

from .signaflow import run_flow_analysis


def update_and_analyse(decoder, label, now, **flow_options):
    """Start the second module on a new access grant."""
    event = decoder.update(label, now)
    if event == "GRANTED":
        return event, run_flow_analysis(**flow_options)
    return event, None
