import unittest

from solution import JobRegistry, JobStatus, compute_job_key


def make_id_sequence(prefix: str):
    counter = {"n": 0}

    def make_id() -> str:
        counter["n"] += 1
        return f"{prefix}-{counter['n']}"

    return make_id


class TestComputeJobKey(unittest.TestCase):
    def test_key_is_order_independent(self):
        config_a = {"base_model": "m1", "rank": 8, "lr": 0.0001}
        config_b = {"lr": 0.0001, "rank": 8, "base_model": "m1"}
        self.assertEqual(compute_job_key(config_a), compute_job_key(config_b))

    def test_key_differs_for_different_configs(self):
        config_a = {"base_model": "m1", "rank": 8}
        config_b = {"base_model": "m1", "rank": 16}
        self.assertNotEqual(compute_job_key(config_a), compute_job_key(config_b))


class TestJobRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = JobRegistry()
        self.make_id = make_id_sequence("job")

    def test_duplicate_submit_while_active_returns_same_id(self):
        config = {"base_model": "m1", "rank": 8}
        job_id_1, created_1 = self.registry.submit(config, self.make_id)
        job_id_2, created_2 = self.registry.submit(config, self.make_id)
        self.assertEqual(job_id_1, job_id_2)
        self.assertTrue(created_1)
        self.assertFalse(created_2)

    def test_resubmit_after_completion_creates_new_job(self):
        config = {"base_model": "m1", "rank": 8}
        job_id_1, _ = self.registry.submit(config, self.make_id)
        self.registry.mark_running(job_id_1)
        self.registry.mark_done(job_id_1, succeeded=True)

        job_id_2, created_2 = self.registry.submit(config, self.make_id)
        self.assertNotEqual(job_id_1, job_id_2)
        self.assertTrue(created_2)
        self.assertEqual(self.registry.get_status(job_id_1), JobStatus.SUCCEEDED)

    def test_different_configs_do_not_collide(self):
        config_a = {"base_model": "m1", "rank": 8}
        config_b = {"base_model": "m1", "rank": 16}
        job_id_a, created_a = self.registry.submit(config_a, self.make_id)
        job_id_b, created_b = self.registry.submit(config_b, self.make_id)
        self.assertNotEqual(job_id_a, job_id_b)
        self.assertTrue(created_a)
        self.assertTrue(created_b)
        self.assertEqual(self.registry.active_job_count(), 2)

    def test_stale_completion_does_not_clear_newer_job(self):
        config = {"base_model": "m1", "rank": 8}
        job_id_1, _ = self.registry.submit(config, self.make_id)
        self.registry.mark_done(job_id_1, succeeded=False)

        job_id_2, _ = self.registry.submit(config, self.make_id)
        self.registry.mark_done(job_id_1, succeeded=True)

        self.assertEqual(self.registry.active_job_count(), 1)
        self.assertEqual(self.registry.get_status(job_id_2), JobStatus.QUEUED)


if __name__ == "__main__":
    unittest.main()
