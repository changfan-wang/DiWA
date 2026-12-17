import unittest

import numpy as np

from diwa import fuse, patient_split, retrieve


class RetrievalTest(unittest.TestCase):
    def test_independent_queries_and_union(self):
        queries = np.eye(2)
        result = retrieve([[1, 2], [8, 0], [0, 7]], queries, queries[::-1])
        np.testing.assert_array_equal(result.indices[:, :, 0], [[1, 2], [2, 1]])
        np.testing.assert_array_equal(result.union, [1, 2])
        np.testing.assert_allclose(result.initial_scores, [20.0, 20.0])

    def test_percentile_rounds_up_and_ties_are_stable(self):
        queries = np.eye(2)
        for n, k in [(1, 1), (100, 1), (101, 2), (299, 3)]:
            r = retrieve(np.ones((n, 2)), queries, queries)
            np.testing.assert_array_equal(r.indices, np.tile(np.arange(k), (2, 2, 1)))

    def test_invalid_embeddings(self):
        with self.assertRaises(ValueError):
            retrieve([[0, 0]], np.eye(2), np.eye(2))
        with self.assertRaises(ValueError):
            retrieve(np.ones((5, 2)), np.eye(2), np.eye(3))


class PatientSplitTest(unittest.TestCase):
    def test_disjoint_and_reproducible(self):
        ids = np.arange(24)
        labels = ids % 3
        support, evaluation = patient_split(ids, labels, k=2, seed=0)
        self.assertEqual(len(evaluation), 18)
        self.assertTrue(set(support).isdisjoint(evaluation))
        np.testing.assert_array_equal(np.bincount(labels[support]), [2, 2, 2])
        np.testing.assert_array_equal(patient_split(ids, labels, k=2, seed=0)[0], support)
        np.testing.assert_array_equal(np.union1d(support, evaluation), ids)

    def test_no_leakage_or_exhausted_class(self):
        for ids, k in [([1, 1, 2, 3], 1), ([1, 2, 3, 4], 2)]:
            with self.assertRaises(ValueError):
                patient_split(ids, [0, 0, 1, 1], k=k, seed=3)


class FusionTest(unittest.TestCase):
    def test_median_range_and_weighting(self):
        high = np.array([[1, 0], [0, 2], [99, 0]])
        low = np.array([[0, 4], [8, 0], [0, 1]])
        result = fuse(high, low, [[4, 0]], [[0, 4]])
        np.testing.assert_allclose(result, [[0.5, -0.5]])

    def test_no_normalization_from_evaluation_slides(self):
        support = np.eye(3)
        batch = np.array([[0, 3, 1], [4, 5, 6], [1e7, 2, 0]])
        single = fuse(support, support, batch[:1], batch[:1])
        both = fuse(support, support, batch, batch)
        np.testing.assert_allclose(single, both[:1])
        np.testing.assert_allclose(fuse(5*support, support, 5*batch+2, batch), both)

    def test_constant_support_and_incompatible_columns(self):
        z = np.zeros((2, 2))
        np.testing.assert_allclose(fuse(z, z, [[0, 2]], [[0, 2]]), [[-1, 1]])
        with self.assertRaises(ValueError):
            fuse(z, z, np.eye(3), np.eye(3))


if __name__ == "__main__":
    unittest.main()
