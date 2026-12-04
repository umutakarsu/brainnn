def pytest_configure(config):
    config.addinivalue_line(
        "markers", "brian2: runs a short Brian2 simulation (deselect with -m 'not brian2')")
