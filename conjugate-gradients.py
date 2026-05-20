import numpy as np

class QuadraticFunction():
    def __init__(self,
                 A,
                 b,
                 c,
    ):
        self.A = A
        self.b = b
        self.c = c
    def __call__(self, x):
        return ((1/2) * x.transpose() @ self.A @ x - self.b.transpose() @ x + self.c)[0,0]

def conjugate_gradients(A,
                        b,
                        x_0) -> None:
    x = x_0
    d = r = b - A @ x
    dim = x.shape[0]

    alpha = beta = 0

    for i in range(1, dim+1):
        Ad = A @ d

        alpha_numerator = (r.transpose() @ r)[0,0]
        alpha_denominator = (d.transpose() @ Ad)[0,0]
        alpha = alpha_numerator / alpha_denominator

        x += alpha * d
        new_r = r - alpha * Ad

        beta_numerator = (new_r.transpose() @ new_r)[0,0]
        beta_denominator = (r.transpose() @ r)[0,0]
        beta = beta_numerator / beta_denominator

        d = new_r + beta * d
        r = new_r


def main() -> None:
    A = np.matrix([[3, 2],[2, 6]], dtype=float)
    b = np.matrix([[2], [-8]], dtype=float)
    c = 0
    f = QuadraticFunction(A,b,c)
    
    x = np.zeros_like(b, dtype=float)
    conjugate_gradients(A,b,x)
    print(x)


if __name__ == "__main__":
    main()
