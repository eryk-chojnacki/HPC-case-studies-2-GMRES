import scipy.io
import gmres
import numpy as np

def run_test(gmres_impl = gmres.givens_gmres_conditional_res):

	mat_dict = scipy.io.loadmat("cdde6.mat", mdict=locals(), chars_as_strings=True, simplify_cells=True)
	Problem = mat_dict["Problem"]
	print(Problem)
	A = Problem["A"]
	print(A.shape)

	np.random.seed(1592)
	# generate a few random x vectors, and time how long it takes
	for i in range(100):
		x = np.random.rand((A.shape[1]))

		b = A @ x
		x_sol = gmres_impl(A, b, conv=1e-10)
		rel_error = np.linalg.norm(x_sol - x, 2)/np.linalg.norm(x)
		print(f"[{i}] relative error is {rel_error}")

if __name__ == "__main__":
	run_test()

#a = scipy.io.mmread("cdde6/cdde6.mtx")
#print(a)
