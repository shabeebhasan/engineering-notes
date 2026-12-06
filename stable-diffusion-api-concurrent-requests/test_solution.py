import unittest

from solution import Scheduler


class SchedulerTests(unittest.TestCase):
    def test_admits_up_to_active_limit(self):
        scheduler = Scheduler(max_active=2, max_queued=2)
        self.assertEqual(scheduler.submit("a"), "started")
        self.assertEqual(scheduler.submit("b"), "started")
        self.assertEqual(scheduler.active, {"a", "b"})

    def test_finish_promotes_oldest_waiting_job(self):
        scheduler = Scheduler(max_active=1, max_queued=2)
        scheduler.submit("a")
        scheduler.submit("b")
        scheduler.submit("c")
        self.assertEqual(scheduler.finish("a"), "b")
        self.assertEqual(scheduler.active, {"b"})
        self.assertEqual(scheduler.waiting, ["c"])

    def test_rejects_when_queue_is_full(self):
        scheduler = Scheduler(max_active=1, max_queued=1)
        scheduler.submit("a")
        self.assertEqual(scheduler.submit("b"), "queued")
        self.assertEqual(scheduler.submit("c"), "full")

    def test_rejects_duplicate_active_or_queued_ids(self):
        scheduler = Scheduler(max_active=1, max_queued=1)
        scheduler.submit("a")
        scheduler.submit("b")
        self.assertEqual(scheduler.submit("a"), "duplicate")
        self.assertEqual(scheduler.submit("b"), "duplicate")

    def test_cancel_queued_and_active_job(self):
        scheduler = Scheduler(max_active=1, max_queued=1)
        scheduler.submit("a")
        scheduler.submit("b")
        self.assertEqual(scheduler.cancel("b"), "cancelled")
        self.assertEqual(scheduler.cancel("a"), "cancelled")
        self.assertEqual(scheduler.active, set())
        self.assertEqual(scheduler.cancel("unknown"), "missing")


if __name__ == "__main__":
    unittest.main()
