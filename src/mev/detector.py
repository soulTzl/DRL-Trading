"""MEV Detection Engine"""

class MEVDetector:
    """Detect MEV extraction patterns"""

    def __init__(self):
        self.detected_attacks = {
            'sandwich': [],
            'frontrun': [],
            'backrun': []
        }

    def detect_sandwich_attacks(self, transactions):
        """
        Identify sandwich attack patterns.

        Pattern:
        1. Attacker front-runs with buy
        2. Victim's buy executes at worse price
        3. Attacker back-runs with sell
        """
        sandwiches = []

        for i in range(1, len(transactions) - 1):
            tx_before = transactions[i - 1]
            tx_victim = transactions[i]
            tx_after = transactions[i + 1]

            # Check pattern
            is_sandwich = (
                tx_before.get('action') == 'buy' and
                tx_victim.get('action') == 'buy' and
                tx_after.get('action') == 'sell' and
                tx_before.get('sender') == tx_after.get('sender') and
                tx_before.get('sender') != tx_victim.get('sender')
            )

            if is_sandwich:
                profit = self._calculate_sandwich_profit(
                    tx_before, tx_victim, tx_after
                )
                sandwiches.append({
                    'victim_tx': tx_victim,
                    'attacker': tx_before.get('sender'),
                    'profit': profit
                })

        return sandwiches

    def _calculate_sandwich_profit(self, frontrun, victim, backrun):
        """Calculate attacker's profit"""
        # Simplified profit calculation
        return frontrun.get('amount', 0) * 0.01  # 1% profit estimate
