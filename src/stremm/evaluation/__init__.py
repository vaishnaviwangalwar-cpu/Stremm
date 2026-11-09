"""Evaluation harness (EVL-1..5): scenarios, systems, metrics, statistics, and reports.

Delays are measured in stream time (items), not wall time. Shadow training in the harness is
synchronous, so T_t is zero by construction and recovery is dominated by detection delay and
by the time to collect validation labels.
"""
