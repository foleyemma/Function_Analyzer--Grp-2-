pa#!/usr/bin/env python3

import abc
import math
import re
import argparse
import sys
import json
from typing import Tuple, Optional, List
from textwrap import indent
import unittest

# --- Core Module ---
class FunctionBase(abc.ABC):
    """Abstract base class for function analysis."""
    
    @abc.abstractmethod
    def evaluate(self, x: float) -> float:
        """Evaluate function at point x."""
        pass
    
    @abc.abstractmethod
    def derivative(self, x: float) -> float:
        """Calculate derivative at point x."""
        pass

class ParsedFunction(FunctionBase):
    """Parses and evaluates mathematical expressions."""
    
    def __init__(self, func_str: str, x_range: Tuple[float, float] = (-10, 10)):
        self.func_str = func_str
        self.x_min, self.x_max = x_range
        self._validate_function()
    
    def _validate_function(self) -> None:
        """Validate function string."""
        allowed_chars = r'^[0-9x\+\-\*/\^\(\)\s\.]+$'
        if not re.match(allowed_chars, self.func_str):
            raise ValueError("Invalid characters in function expression")
        try:
            self.evaluate(0)
        except Exception as e:
            raise ValueError(f"Invalid function: {str(e)}")
    
    def evaluate(self, x: float) -> float:
        """Evaluate function at point x using eval with safety."""
        try:
            return eval(self.func_str, {"__builtins__": None}, 
                       {"x": x, "math": math})
        except Exception as e:
            raise ValueError(f"Evaluation error: {str(e)}")
    
    def derivative(self, x: float, h: float = 1e-6) -> float:
        """Calculate numerical derivative."""
        try:
            return (self.evaluate(x + h) - self.evaluate(x - h)) / (2 * h)
        except Exception as e:
            raise ValueError(f"Derivative calculation error: {str(e)}")

# --- Numerical Methods Module ---
class NumericalMethods:
    """Implements numerical methods for function analysis."""
    
    def __init__(self, function: FunctionBase):
        self.function = function
    
    def bisection(self, a: float, b: float, tol: float = 1e-6, 
                 max_iter: int = 100) -> Tuple[Optional[float], str]:
        """Find root using bisection method."""
        try:
            if self.function.evaluate(a) * self.function.evaluate(b) >= 0:
                return None, "Function must have opposite signs at interval ends"
            
            iter_count = 0
            while (b - a) / 2 > tol and iter_count < max_iter:
                c = (a + b) / 2
                fc = self.function.evaluate(c)
                if abs(fc) < tol:
                    return c, f"Root found at x={c:.6f} after {iter_count} iterations"
                if fc * self.function.evaluate(a) < 0:
                    b = c
                else:
                    a = c
                iter_count += 1
            root = (a + b) / 2
            return root, f"Root found at x={root:.6f} after {iter_count} iterations"
        except Exception as e:
            return None, f"Bisection method error: {str(e)}"
    
    def newton_raphson(self, x0: float, tol: float = 1e-6, 
                      max_iter: int = 100) -> Tuple[Optional[float], str]:
        """Find root using Newton-Raphson method."""
        try:
            x = x0
            iter_count = 0
            while iter_count < max_iter:
                fx = self.function.evaluate(x)
                dfx = self.function.derivative(x)
                if abs(dfx) < 1e-10:
                    return None, "Derivative too small, method failed"
                x_new = x - fx / dfx
                if abs(x_new - x) < tol:
                    return x_new, f"Root found at x={x_new:.6f} after {iter_count} iterations"
                x = x_new
                iter_count += 1
            return None, "Newton-Raphson failed to converge"
        except Exception as e:
            return None, f"Newton-Raphson error: {str(e)}"
    
    def numerical_integral(self, a: float, b: float, n: int = 1000) -> float:
        """Calculate definite integral using trapezoidal rule."""
        try:
            dx = (b - a) / n
            total = 0.5 * (self.function.evaluate(a) + self.function.evaluate(b))
            for i in range(1, n):
                total += self.function.evaluate(a + i * dx)
            return total * dx
        except Exception as e:
            raise ValueError(f"Integration error: {str(e)}")

# --- Analysis Module ---
class FunctionAnalyzer:
    """Analyzes mathematical functions and generates reports."""
    
    def __init__(self, function: FunctionBase, x_range: Tuple[float, float]):
        self.function = function
        self.x_min, self.x_max = x_range
        self.numerical = NumericalMethods(function)
    
    def find_critical_points(self, n_points: int = 1000) -> List[float]:
        """Find critical points where derivative is zero."""
        try:
            points = []
            dx = (self.x_max - self.x_min) / n_points
            for i in range(n_points):
                x = self.x_min + i * dx
                deriv = self.function.derivative(x)
                if abs(deriv) < 1e-6:
                    points.append(x)
            return sorted(points)
        except Exception as e:
            raise ValueError(f"Critical points error: {str(e)}")
    
    def find_inflection_points(self, n_points: int = 1000) -> List[float]:
        """Find inflection points using second derivative."""
        try:
            points = []
            dx = (self.x_max - self.x_min) / n_points
            for i in range(n_points):
                x = self.x_min + i * dx
                second_deriv = (self.function.derivative(x + dx) - 
                              self.function.derivative(x)) / dx
                if abs(second_deriv) < 1e-6:
                    points.append(x)
            return sorted(points)
        except Exception as e:
            raise ValueError(f"Inflection points error: {str(e)}")
    
    def get_domain_range(self, n_points: int = 1000) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Calculate domain and range."""
        try:
            dx = (self.x_max - self.x_min) / n_points
            y_values = [self.function.evaluate(self.x_min + i * dx) 
                       for i in range(n_points + 1)]
            return (self.x_min, self.x_max), (min(y_values), max(y_values))
        except Exception as e:
            raise ValueError(f"Domain/range error: {str(e)}")
    
    def save_report(self, filename: str) -> str:
        """Generate and save analysis report."""
        try:
            domain, range_ = self.get_domain_range()
            crit_points = self.find_critical_points()
            infl_points = self.find_inflection_points()
            root, root_msg = self.numerical.bisection(self.x_min, self.x_max)
            integral = self.numerical.numerical_integral(self.x_min, self.x_max)
            
            report = {
                "function": self.function.func_str,
                "domain": list(domain),
                "range": list(range_),
                "critical_points": crit_points,
                "inflection_points": infl_points,
                "root": root,
                "root_message": root_msg,
                "integral": integral
            }
            
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            
            return f"""
Function Analysis Report
======================
Function: {self.function.func_str}
Domain: [{domain[0]:.4f}, {domain[1]:.4f}]
Range: [{range_[0]:.4f}, {range_[1]:.4f}]
Critical Points: {', '.join(f'{x:.4f}' for x in crit_points) or 'None'}
Inflection Points: {', '.join(f'{x:.4f}' for x in infl_points) or 'None'}
Root (Bisection): {root_msg}
Integral: {integral:.6f}
"""
        except Exception as e:
            raise ValueError(f"Report generation error: {str(e)}")

# --- Plotting Module ---
class ASCIIPlotter:
    """Generates ASCII plots for functions."""
    
    def __init__(self, function: FunctionBase, x_range: Tuple[float, float]):
        self.function = function
        self.x_min, self.x_max = x_range
    
    def generate_plot(self, width: int = 60, height: int = 20) -> str:
        """Generate ASCII plot."""
        try:
            x_values = [self.x_min + i * (self.x_max - self.x_min) / (width - 1) 
                       for i in range(width)]
            y_values = [self.function.evaluate(x) for x in x_values]
            y_min, y_max = min(y_values), max(y_values)
            
            if abs(y_max - y_min) < 1e-6:
                y_min -= 1
                y_max += 1
                
            plot = [[' ' for _ in range(width)] for _ in range(height)]
            
            for i, x in enumerate(x_values):
                y = self.function.evaluate(x)
                if y_min <= y <= y_max:
                    row = int((y - y_min) / (y_max - y_min) * (height - 1))
                    row = height - 1 - row
                    plot[row][i] = '*'
            
            # Add axes
            zero_y = height - 1 - int((0 - y_min) / (y_max - y_min) * (height - 1)) \
                    if y_min <= 0 <= y_max else -1
            zero_x = int((-self.x_min) / (self.x_max - self.x_min) * width) \
                    if self.x_min <= 0 <= self.x_max else -1
            
            if 0 <= zero_y < height:
                for i in range(width):
                    if plot[zero_y][i] == ' ':
                        plot[zero_y][i] = '-'
            if 0 <= zero_x < width:
                for i in range(height):
                    if plot[i][zero_x] == ' ':
                        plot[i][zero_x] = '|'
            if 0 <= zero_y < height and 0 <= zero_x < width:
                plot[zero_y][zero_x] = '+'
            
            return '\n'.join(''.join(row) for row in plot)
        except Exception as e:
            raise ValueError(f"Plotting error: {str(e)}")

# --- CLI Module ---
def main():
    """Command-line interface for function analyzer."""
    parser = argparse.ArgumentParser(description="Function Analysis Tool")
    parser.add_argument("function", help="Mathematical function (e.g., 'x**2 - 4')")
    parser.add_argument("--range", nargs=2, type=float, default=[-10, 10], 
                       help="Range for analysis (min max)")
    parser.add_argument("--output", default="analysis.json", 
                       help="Output report filename")
    
    args = parser.parse_args()
    
    try:
        function = ParsedFunction(args.function, tuple(args.range))
        analyzer = FunctionAnalyzer(function, tuple(args.range))
        plotter = ASCIIPlotter(function, tuple(args.range))
        
        report = analyzer.save_report(args.output)
        plot = plotter.generate_plot()
        
        print(report)
        print("\nASCII Plot:")
        print(indent(plot, "  "))
        print(f"\nReport saved to {args.output}")
    except ValueError as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {str(e)}", file=sys.stderr)
        sys.exit(1)

# --- Unit Tests Module ---
class TestFunctionAnalyzer(unittest.TestCase):
    def setUp(self):
        self.func = ParsedFunction("x**2 - 4", (-5, 5))
        self.numerical = NumericalMethods(self.func)
        self.analyzer = FunctionAnalyzer(self.func, (-5, 5))
    
    def test_function_evaluation(self):
        self.assertAlmostEqual(self.func.evaluate(0), -4)
        self.assertAlmostEqual(self.func.evaluate(2), 0)
        with self.assertRaises(ValueError):
            ParsedFunction("invalid_func")
    
    def test_bisection(self):
        root, _ = self.numerical.bisection(1, 3)
        self.assertAlmostEqual(root, 2, places=5)
        root, _ = self.numerical.bisection(-3, -1)
        self.assertAlmostEqual(root, -2, places=5)
    
    def test_newton_raphson(self):
        root, _ = self.numerical.newton_raphson(1.5)
        self.assertAlmostEqual(root, 2, places=5)
        root, _ = self.numerical.newton_raphson(-1.5)
        self.assertAlmostEqual(root, -2, places=5)
    
    def test_derivative(self):
        self.assertAlmostEqual(self.func.derivative(1), 2, places=4)
    
    def test_integral(self):
        integral = self.numerical.numerical_integral(-2, 2)
        self.assertAlmostEqual(integral, -16/3, places=4)
    
    def test_critical_points(self):
        points = self.analyzer.find_critical_points()
        self.assertAlmostEqual(points[0], 0, places=4)
    
    def test_plotting(self):
        plotter = ASCIIPlotter(self.func, (-5, 5))
        plot = plotter.generate_plot()
        self.assertIsInstance(plot, str)
        self.assertIn('*', plot)
        self.assertIn('-', plot)
        self.assertIn('|', plot)

if __name__ == "__main__":
    # Check if running tests or main program
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        sys.argv.pop(1)  # Remove --test argument
        unittest.main()
    else:
        main()