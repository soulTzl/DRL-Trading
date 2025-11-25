from setuptools import setup, find_packages

setup(
    name="drl-trading-system",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "gym>=0.26.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "TA-Lib>=0.4.26",
    ],
    author="Your Name",
    author_email="your.email@example.com",
    description="Deep RL trading system for cryptocurrency portfolios",
    keywords="reinforcement-learning trading cryptocurrency ppo lstm",
    python_requires=">=3.8",
)
