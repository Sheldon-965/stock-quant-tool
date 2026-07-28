#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import unittest

from stock_quant import Bar, backtest, crossover_signals, sma


class TestStockQuant(unittest.TestCase):
    def test_sma(self):
        self.assertEqual(sma([1.0, 2.0, 3.0, 4.0], 2), [None, 1.5, 2.5, 3.5])

    def test_crossover_signals(self):
        fast = [None, 1.0, 3.0, 1.0]
        slow = [None, 2.0, 2.0, 2.0]
        self.assertEqual(crossover_signals(fast, slow), [0, 0, 1, -1])

    def test_backtest_opens_position_after_signal(self):
        bars = [
            Bar("2025-01-01", 12.0, 12.5, 11.5, 12.0, 1000),
            Bar("2025-01-02", 10.0, 10.5, 9.5, 10.0, 1000),
            Bar("2025-01-03", 11.0, 11.5, 10.5, 11.0, 1000),
            Bar("2025-01-04", 12.0, 13.5, 11.5, 13.0, 1000),
        ]
        result = backtest(bars, fast_window=1, slow_window=2, initial_cash=1000.0, fee_rate=0.001)
        self.assertGreaterEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0].side, "BUY")
        self.assertEqual(result["metrics"]["open_position"], 1)
        self.assertGreater(result["metrics"]["final_equity"], 1000.0)


if __name__ == "__main__":
    unittest.main()
