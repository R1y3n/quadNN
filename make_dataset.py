import json
import random
import math
import cmath
from fractions import Fraction

random.seed(42)

def fmt_num(x):
    """Format number cleanly: int if whole, else trim trailing zeros."""
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        s = f"{x:.4f}".rstrip('0').rstrip('.')
        return s if s else "0"
    return str(x)

def fmt_num_signed(x):
    """Format with explicit sign for middle terms."""
    return fmt_num(x)

def format_equation(a, b, c):
    """Format ax^2 + bx + c = 0 with clear signs."""
    # a term
    if a == 1:
        s = "x^2"
    elif a == -1:
        s = "-x^2"
    else:
        s = f"{fmt_num(a)}x^2"
    # b term
    if b != 0:
        sign = " + " if b > 0 else " - "
        absb = abs(b)
        if abs(absb - 1) < 1e-9:
            s += f"{sign}x"
        else:
            s += f"{sign}{fmt_num(absb)}x"
    # c term
    if c != 0:
        sign = " + " if c > 0 else " - "
        s += f"{sign}{fmt_num(abs(c))}"
    s += " = 0"
    return s

def solve_discriminant(a, b, c):
    delta = b*b - 4*a*c
    lines = []
    lines.append(f"Step 1: Identify coefficients -> a = {fmt_num(a)}, b = {fmt_num(b)}, c = {fmt_num(c)}.")
    lines.append(f"Step 2: Calculate Delta = b^2 - 4ac = ({fmt_num(b)})^2 - 4*({fmt_num(a)})*({fmt_num(c)}) = {fmt_num(delta)}.")
    if delta > 1e-9:
        sqrt_delta = math.sqrt(delta)
        x1 = (-b + sqrt_delta) / (2*a)
        x2 = (-b - sqrt_delta) / (2*a)
        lines.append("Step 3: Delta > 0, so there are two real roots.")
        lines.append(f"Step 4: Compute x1 = (-b + sqrt(Delta)) / (2a) = ({fmt_num(-b)} + {fmt_num(sqrt_delta)}) / ({fmt_num(2*a)}) = {fmt_num(x1)}.")
        lines.append(f"Step 5: Compute x2 = (-b - sqrt(Delta)) / (2a) = ({fmt_num(-b)} - {fmt_num(sqrt_delta)}) / ({fmt_num(2*a)}) = {fmt_num(x2)}.")
        lines.append(f"Final Result: Roots: x1 = {fmt_num(x1)}, x2 = {fmt_num(x2)}")
    elif abs(delta) <= 1e-9:
        x = -b / (2*a)
        lines.append("Step 3: Delta = 0, so there is one real repeated root.")
        lines.append(f"Step 4: Compute x = -b / (2a) = ({fmt_num(-b)}) / ({fmt_num(2*a)}) = {fmt_num(x)}.")
        lines.append(f"Final Result: Roots: x1 = {fmt_num(x)}, x2 = {fmt_num(x)}")
    else:
        sqrt_abs = math.sqrt(abs(delta))
        real = -b / (2*a)
        imag = sqrt_abs / (2*abs(a))
        # sign of imag follows 1/(2a)
        imag_signed = sqrt_abs / (2*a)
        # represent as real + imag*i
        xi1 = complex(real, abs(imag_signed))
        xi2 = complex(real, -abs(imag_signed))
        def fmt_complex(z):
            r = fmt_num(z.real)
            im = fmt_num(abs(z.imag))
            sign = "+" if z.imag >= 0 else "-"
            return f"{r} {sign} {im}i"
        lines.append("Step 3: Delta < 0, so there are two complex roots.")
        lines.append(f"Step 4: Compute x1 = {fmt_complex(xi1)}.")
        lines.append(f"Step 5: Compute x2 = {fmt_complex(xi2)}.")
        lines.append(f"Final Result: Roots: x1 = {fmt_complex(xi1)}, x2 = {fmt_complex(xi2)}")
    return "\n".join(lines)

def solve_completing_square(a, b, c):
    # work with normalized form
    b1 = b / a
    c1 = c / a
    rhs = -c1
    half = b1 / 2
    half_sq = half * half
    right = rhs + half_sq
    lines = []
    lines.append(f"Step 1: Divide equation by a ({fmt_num(a)}) -> x^2 + ({fmt_num(b1)})x + ({fmt_num(c1)}) = 0.")
    lines.append(f"Step 2: Move constant term to RHS -> x^2 + ({fmt_num(b1)})x = {fmt_num(rhs)}.")
    lines.append(f"Step 3: Compute square of half coefficient -> ({fmt_num(b1)} / 2)^2 = {fmt_num(half_sq)}.")
    lines.append(f"Step 4: Add {fmt_num(half_sq)} to both sides -> (x + {fmt_num(half)})^2 = {fmt_num(right)}.")
    def fmt_complex(z):
        r = fmt_num(z.real)
        im = fmt_num(abs(z.imag))
        sign = "+" if z.imag >= 0 else "-"
        return f"{r} {sign} {im}i"
    if right >= -1e-9:
        if right < 0: right = 0.0
        sqrt_r = math.sqrt(right)
        x1 = -half + sqrt_r
        x2 = -half - sqrt_r
        lines.append(f"Step 5: Take square root -> x + {fmt_num(half)} = +/- {fmt_num(sqrt_r)}.")
        lines.append(f"Step 6: Solve for x -> x1 = {fmt_num(x1)}, x2 = {fmt_num(x2)}.")
        lines.append(f"Final Result: Roots: x1 = {fmt_num(x1)}, x2 = {fmt_num(x2)}")
    else:
        sqrt_r = math.sqrt(abs(right))
        x1 = complex(-half, sqrt_r)
        x2 = complex(-half, -sqrt_r)
        lines.append(f"Step 5: Take square root -> x + {fmt_num(half)} = +/- {fmt_num(sqrt_r)}i.")
        lines.append(f"Step 6: Solve for x -> x1 = {fmt_complex(x1)}, x2 = {fmt_complex(x2)}.")
        lines.append(f"Final Result: Roots: x1 = {fmt_complex(x1)}, x2 = {fmt_complex(x2)}")
    return "\n".join(lines)

def gen_coeffs():
    # Mostly integers for cleaner/shorter training examples; some decimals.
    while True:
        if random.random() < 0.75:
            a = random.randint(-20, 20)
            b = random.randint(-50, 50)
            c = random.randint(-50, 50)
        else:
            a = round(random.uniform(-20, 20), 1)
            b = round(random.uniform(-50, 50), 1)
            c = round(random.uniform(-50, 50), 1)
        if abs(a) < 0.5:
            continue
        return a, b, c

def make_example(method):
    a, b, c = gen_coeffs()
    eq = format_equation(a, b, c)
    if method == "delta":
        instruction = f"Solve the quadratic equation using the Discriminant (Delta) method: {eq}"
        output = solve_discriminant(a, b, c)
    else:
        instruction = f"Solve the quadratic equation by completing the square: {eq}"
        output = solve_completing_square(a, b, c)
    return {"instruction": instruction, "output": output}

def main():
    n = 20000  # 10k per method
    out_path = "quadratic_cot_dataset.jsonl"
    seen = set()
    count = 0
    with open(out_path, "w") as f:
        while count < n:
            method = "delta" if count % 2 == 0 else "square"
            ex = make_example(method)
            key = ex["instruction"]
            if key in seen:
                continue
            seen.add(key)
            # keep examples that fit comfortably
            text = ex["instruction"] + ex["output"]
            if len(text) > 420:
                continue
            f.write(json.dumps(ex) + "\n")
            count += 1
    print(f"Wrote {count} examples to {out_path}")

if __name__ == "__main__":
    main()
