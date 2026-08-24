import numpy as np
df = np.array(([100, 200, np.inf, 300], [400, 500,1, 600]))
print(np.isinf(df))
