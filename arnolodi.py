import numpy as np

SLAB_LEN = 500

def ArnoldiIterator(A, b, max_iter = None, epsilon = 1e-12):
	if max_iter == None:
		max_iter = A.shape[0] - 1
	allocation_len = min(max_iter, SLAB_LEN)
	Q = np.empty((A.shape[0], allocation_len), order='F')
	H = np.zeros((allocation_len+1, allocation_len))
	Q[:,0] = b/np.linalg.norm(b, 2)

	for n in range(max_iter):
		# reallocate memory
		if n+2 > allocation_len:
			old_allocation_len = allocation_len
			allocation_len += SLAB_LEN

			Qold = Q
			Q = np.empty((A.shape[0], allocation_len), order='F')
			Q[:, :old_allocation_len] = Qold
			del Qold

			Hold = H
			H = np.zeros((allocation_len+1, allocation_len))
			H[:old_allocation_len+1, :old_allocation_len] = Hold
			del Hold


		v = A @ Q[:, n]
		for j in range(n+1):
			H[j, n] = np.dot(Q[:,j].conj(), v)
			v -= H[j, n]*Q[:,j]
		normv = np.linalg.norm(v, 2)
		H[n+1,n] = normv
		if normv > epsilon:
			Q[:,n+1] = v/H[n+1,n]
		yield H[:n+2,:n+1], Q[:,:n+2], Q[:,:n+1]
		if normv < epsilon:
			return
