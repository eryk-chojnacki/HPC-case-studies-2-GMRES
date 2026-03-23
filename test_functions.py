from typing import Union
import unittest
import arnolodi
import gmres
import numpy as np
from scipy.linalg import solve_triangular

TOLERANCE = 1e-11

class TestGives(unittest.TestCase):
	def test_gives_rotation(self, m=100, should_cache_q = False):
		A = np.random.rand(m+1, m)
		A = np.triu(A, -1)
		x = np.random.rand(m)
		b = A@x
		omega = np.eye(1)
		h_trig = None
		# test the intermediate products are all upper diagonal
		for n in range(0, m):
			H = A[:n+2,:n+1]
			omega, h_trig= gmres.update_givens(H, h_trig if should_cache_q else None, omega, n)
			np.testing.assert_allclose(h_trig, np.triu(h_trig), rtol=TOLERANCE, atol=TOLERANCE)

		# test the final result
		R = omega@A
		g = omega@b
		np.testing.assert_allclose(R, np.triu(R), rtol=TOLERANCE, atol=TOLERANCE)
		# last zero is empty
		# and last vector entry is also empty
		np.testing.assert_allclose(R[-1,:], 0, rtol=TOLERANCE, atol=TOLERANCE)
		np.testing.assert_allclose(g[-1], 0, rtol=TOLERANCE, atol=TOLERANCE)
		x_sol = solve_triangular(R[:-1, :], g[:-1])
		np.testing.assert_allclose(x, x_sol, rtol=1e-4, atol=1e-4)

	def test_gives_rotation_cache_q(self, m=100):
		self.test_gives_rotation(m=m, should_cache_q=True)



# verify the Annoldi iterator looks correct
class TestArnoldi(unittest.TestCase):
	def test_check_relation(self, m=200, n:Union[int,None]=10):

		A = np.random.rand(m, m)
		b = np.random.rand(m)

		counter = 0

		for H, Qn, Qnprev in arnolodi.ArnoldiIterator(A, b, max_iter=n):
			lhs = A @ Qnprev
			rhs = Qn @ H
			np.testing.assert_allclose(lhs, rhs, rtol=TOLERANCE, atol=TOLERANCE)
			QtQ = Qn.T @ Qn
			np.testing.assert_allclose(QtQ, np.eye(QtQ.shape[0]), rtol=TOLERANCE, atol=TOLERANCE)
			counter += 1
			self.assertEqual(Qn.shape[1], np.linalg.matrix_rank(Qn))
			self.assertEqual(Qn.shape[1], np.linalg.matrix_rank(Qn))
		if n is not None:
			self.assertEqual(n, counter)
		else:
			self.assertEqual(np.linalg.matrix_rank(A), np.linalg.matrix_rank(Qn))

	def test_no_max_iter(self, m=200):
		self.test_check_relation(m=m, n=None)

	def test_large_matrix(self, m=1000, n=50):
		self.test_check_relation(m=m, n=n)

class TestGMRES(unittest.TestCase):
	def _do_test_gmres_implementation(self, gmres, size=200):
		A = np.random.rand(size, size)
		x = np.random.rand(size)
		b = A@x
		for conv in [  1e-1, 1e-5, 1e-6]:
			x_gmres = gmres(A, b, conv=conv)
			np.testing.assert_allclose(x, x_gmres, atol=conv*500)

	def test_basic_gmres(self, size=50):
		self._do_test_gmres_implementation(gmres.baseline_gmres, size=size)

	def test_basic_gmres_large(self):
		self.test_basic_gmres(size=30)

	def test_gives_gmres(self, size=50):
		self._do_test_gmres_implementation(gmres.givens_gmres, size=size)

	def test_gives_gmres_smart(self, size=50):
		self._do_test_gmres_implementation(gmres.givens_gmres_conditional_res, size=size)


if __name__ == '__main__':
	unittest.main()