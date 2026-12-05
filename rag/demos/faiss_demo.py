import faiss
import numpy as np
vectors=np.array([[1,0],[0,1],[0.8,0.6]],dtype=np.float32)
print(vectors.shape)
dimension = vectors.shape[1]
index=faiss.IndexFlatIP(dimension)
index.add(vectors)
print(index.ntotal)
query_vector = np.array([
    [0.6, 0.8]
], dtype=np.float32)
query_vector = query_vector.reshape(1, -1)
scores, indices = index.search(query_vector, 2)

print(scores)

print(indices)
