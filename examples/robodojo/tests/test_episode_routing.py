import unittest
from collections import Counter
from dataclasses import FrozenInstanceError

from examples.robodojo.episode_routing import ROUTER, select_route


class EpisodeRoutingTest(unittest.TestCase):
    def setUp(self):
        self.workers = [dict(id=str(port), url=f"http://192.0.2.41:{port}", worker_type="regular", model_id="model", is_healthy=True, metadata={"tp_size": "2"}) for port in (15006, 15002, 15004, 15000)]
        self.infos = {worker["url"] + "/model_info": {"model_path": "model", "weight_version": "7"} for worker in self.workers}

    def get_json(self, url):
        return {"workers": self.workers} if url == ROUTER + "/workers" else self.infos[url]

    def pin(self, slot):
        return select_route(ROUTER + "/generate", slot, "model", self.get_json)

    def test_all_slots_are_balanced_and_order_independent(self):
        routes = [self.pin(slot) for slot in range(8)]
        self.assertEqual(Counter(route.engine_index for route in routes), {0: 2, 1: 2, 2: 2, 3: 2})
        self.workers.reverse()
        self.assertEqual(routes, [self.pin(slot) for slot in range(8)])
        self.assertEqual([route.endpoint.rsplit(":", 1)[-1] for route in routes], [f"{port}/generate" for port in (15000, 15002, 15004, 15006)] * 2)

    def test_pin_is_immutable_and_rejects_changed_version(self):
        route = self.pin(1)
        with self.assertRaises(FrozenInstanceError):
            route.endpoint = "changed"
        route.attest({"weight_version": "7"})
        for meta in ({"weight_version": "8"}, {}):
            with self.assertRaises(ValueError):
                route.attest(meta)

    def test_refuses_unavailable_worker(self):
        self.workers.pop()
        with self.assertRaises(ValueError):
            self.pin(0)

    def test_refuses_split_versions(self):
        next(iter(self.infos.values()))["weight_version"] = "8"
        with self.assertRaises(ValueError):
            self.pin(0)

    def test_refuses_unexpected_registry_entries(self):
        for field, value in (("is_healthy", False), ("model_id", "other"), ("url", "http://127.0.0.1:21851"), ("id", self.workers[1]["id"]), ("metadata", {"tp_size": "1"})):
            with self.subTest(field=field):
                previous = self.workers[0][field]
                self.workers[0][field] = value
                try:
                    with self.assertRaises(ValueError):
                        self.pin(0)
                finally:
                    self.workers[0][field] = previous

    def test_refuses_invalid_slot(self):
        for value in (-1, 8, True):
            with self.assertRaises(ValueError):
                self.pin(value)


if __name__ == "__main__":
    unittest.main()
