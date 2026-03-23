import scipy.io
import gmres
import numpy as np

def run_test():
	mat_dict = scipy.io.loadmat("parabolic_fem.mat", chars_as_strings=True, simplify_cells=True)
	Problem = mat_dict["Problem"]
	print(Problem)
	A = Problem["A"]
	print(A.shape)
	
	
	np.random.seed(1592)
	x = np.random.rand((A.shape[1]))
	
	b = A @ x
	x_sol = gmres.givens_gmres_conditional_res(A, b, conv=1e-4, max_iter=1000)
	rel_error = np.linalg.norm(x_sol - x, 2)/np.linalg.norm(x)
	print(rel_error)

if __name__ == "__main__":
	run_test()

#a = scipy.io.mmread("cdde6/cdde6.mtx")
#print(a)
