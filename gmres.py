import numpy as np
import scipy.sparse
from scipy.linalg import block_diag
from scipy.linalg import solve_triangular
import arnolodi

def givens_matrix_i(h, i):
	"""Gives matrix for step i given h, returns 2x2 matrix, not the full rank form"""
	a = h[i, i]
	b = h[i+1, i]
	dem = np.sqrt(a**2 + b**2)
	s = b/dem
	c = a/dem

	mat = np.empty((2,2))
	mat[0, 0] = c
	mat[0, 1] = s
	mat[1, 0] = -s
	mat[1, 1] = c

	return mat

def update_givens(h, oldR=None, oldQ=np.eye(1), i=0):
	"""
	Update Gives rotation matrix, given previous R and Q

	Uses block mat-mult to avoid re-computing too much, does reallocate memory however
	(block_diag)
	"""
	# pad saved Q out to the new size
	# and calculate new R (using block matmul)
	
	if oldR is not None:
		a = oldR
		b = oldQ@h[:-1, -1][:, None]
		c = np.zeros((1, h.shape[1] - 1))
		d = h[-1, -1]
		newR = np.block([
    		[a, b],
    		[c, d]
		])
		newQ = block_diag(oldQ, [1])
	else:
		# fallback
		newQ = block_diag(oldQ, [1])
		newR = newQ@h

	# do in place multiplication by the 2x2 gives rotation matrix
	omegai = givens_matrix_i(newR, i)
	newR[-2:, :] = omegai @ newR[-2:, :]
	newQ[-2:, :] = omegai @ newQ[-2:, :]

	return newQ, newR


def baseline_gmres(A, b, conv = 1e-8, max_iter=None):
	"""Baseline GMRES implementation, version 1"""
	x_n = np.zeros(A.shape[0])
	target = np.zeros(A.shape[0]+1)
	target[0] = np.linalg.norm(b)
	if max_iter is None:
		max_iter = A.shape[0]

	for H, _, Qnprev in arnolodi.ArnoldiIterator(A, b, max_iter=max_iter):
		y, _, _,_ = np.linalg.lstsq(H, target[:H.shape[0]], rcond=None)
		x_n = Qnprev @ y
		res_norm = np.linalg.norm(A@x_n - b, 2)
		if res_norm < conv:
			break
	return x_n

def givens_gmres(A, b, conv = 1e-8, max_iter=None, smart_x_build=False, verbose=False):
	"""GMRES using Givens rotation, with unconditional GM-RES approximation construction (unless smart_x_build is set), version 2"""
	x_n = np.zeros(A.shape[0])

	bnorm = np.linalg.norm(b)

	if max_iter is None:
		max_iter = A.shape[0]

	omega = np.eye(1)
	i = 0
	h_trig = None
	
	for H, _, Qnprev in arnolodi.ArnoldiIterator(A, b, max_iter=max_iter):
		omega, h_trig= update_givens(H, h_trig, omega, i)
		
		i += 1
		# if we are on the last iteration unconditionally build the solution
		if smart_x_build and not i +1 >= max_iter and abs(bnorm*omega[-1, 0]) > conv:
			if verbose:
				print(f"[{i}] continuing as |{bnorm*omega[-1, 0]}| > {conv}")
			continue
		

		g = bnorm*omega[:-1, 0]
		if verbose or smart_x_build:
			print(f"Step {i} building solution explicitly", g[-1])
		y_sol = solve_triangular(h_trig[:-1, :], g)
		x_n = Qnprev @ y_sol
		res_norm = np.linalg.norm(A@x_n - b, 2)
		#print(i, res_norm)
		if res_norm <= conv:
			break
	return x_n

def givens_gmres_conditional_res(A, b, conv = 1e-8, max_iter=None):
	"""GMRES using Givens rotation, with unconditional GM-RES approximation construction only once the residue norm approximation is low enough, version 3"""
	return givens_gmres(A, b, conv=conv, max_iter=max_iter, smart_x_build=True)