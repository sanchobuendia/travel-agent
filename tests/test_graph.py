import unittest

from graph import route_after_root
from state import RouterDecision


class RouteAfterRootTests(unittest.TestCase):
    def test_returns_blocked_when_guardrail_fails(self):
        state = {
            "router_decision": RouterDecision(
                needs_weather=False,
                needs_rag=False,
                destination_city=None,
                destination_country=None,
                query_intent="blocked",
                guardrail_passed=False,
                rejection_reason="blocked",
            )
        }

        self.assertEqual(route_after_root(state), "blocked")

    def test_routes_only_to_data_collector_when_only_weather_is_needed(self):
        state = {
            "router_decision": RouterDecision(
                needs_weather=True,
                needs_rag=False,
                destination_city="Paris",
                destination_country="France",
                query_intent="weather",
                guardrail_passed=True,
                rejection_reason=None,
            )
        }

        self.assertEqual(route_after_root(state), ["data_collector"])

    def test_routes_only_to_rag_when_only_rag_is_needed(self):
        state = {
            "router_decision": RouterDecision(
                needs_weather=False,
                needs_rag=True,
                destination_city=None,
                destination_country=None,
                query_intent="tips",
                guardrail_passed=True,
                rejection_reason=None,
            )
        }

        self.assertEqual(route_after_root(state), ["rag"])

    def test_routes_to_both_nodes_when_both_are_needed(self):
        state = {
            "router_decision": RouterDecision(
                needs_weather=True,
                needs_rag=True,
                destination_city="Paris",
                destination_country="France",
                query_intent="combined",
                guardrail_passed=True,
                rejection_reason=None,
            )
        }

        self.assertEqual(route_after_root(state), ["data_collector", "rag"])

    def test_routes_directly_to_synthesis_when_no_collection_is_needed(self):
        state = {
            "router_decision": RouterDecision(
                needs_weather=False,
                needs_rag=False,
                destination_city=None,
                destination_country=None,
                query_intent="general",
                guardrail_passed=True,
                rejection_reason=None,
            )
        }

        self.assertEqual(route_after_root(state), "synthesis")
