from flask import Flask, render_template, jsonify, request
import math

app = Flask(__name__)

def compute_gradient(W, t):
    phases = [0, math.pi / 3, 2 * math.pi / 3]
    return [0.5 * math.sin(W[i] * 2 + t * 0.3 + phases[i]) + 0.1 * W[i] for i in range(3)]

def run_adam(W0, eta=0.01, b1=0.9, b2=0.999, eps=1e-8, epochs=10):
    W = list(W0)
    m = [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]
    results = []

    for t in range(1, epochs + 1):
        g = compute_gradient(W, t)
        m_new = [b1 * m[i] + (1 - b1) * g[i] for i in range(3)]
        v_new = [b2 * v[i] + (1 - b2) * g[i] ** 2 for i in range(3)]
        bc1 = 1 - b1 ** t
        bc2 = 1 - b2 ** t
        m_hat = [m_new[i] / bc1 for i in range(3)]
        v_hat = [v_new[i] / bc2 for i in range(3)]
        W_new = [W[i] - eta * m_hat[i] / (math.sqrt(v_hat[i]) + eps) for i in range(3)]

        results.append({
            "t": t,
            "W_prev": [round(x, 6) for x in W],
            "g": [round(x, 6) for x in g],
            "m": [round(x, 6) for x in m_new],
            "v": [round(x, 6) for x in v_new],
            "bc1": round(bc1, 8),
            "bc2": round(bc2, 8),
            "m_hat": [round(x, 6) for x in m_hat],
            "v_hat": [round(x, 6) for x in v_hat],
            "W_new": [round(x, 6) for x in W_new],
        })

        W = W_new
        m = m_new
        v = v_new

    return results

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(force=True)
    W0 = data.get("W0", [0.5, -0.3, 0.8])
    eta = float(data.get("eta", 0.01))
    b1 = float(data.get("b1", 0.9))
    b2 = float(data.get("b2", 0.999))
    eps = float(data.get("eps", 1e-8))
    results = run_adam(W0, eta, b1, b2, eps)
    return jsonify({"epochs": results, "W0": W0})

if __name__ == "__main__":
    app.run(debug=True)
