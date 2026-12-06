def create_soc(df):
    V_min = 6.0
    V_max = 8.4

    df["SOC"] = ((df["voltage_charger"] - V_min) / (V_max - V_min)) * 100
    df["SOC"] = df["SOC"].clip(0, 100)

    return df


def create_thermal_stress(df):
    df["thermal_stress"] = (
        df["temperature_battery"] +
        df["temperature_mosfet"] +
        df["temperature_resistor"]
    ) / 3

    return df


def create_soc(df):
    V_min = 6.0
    V_max = 8.4

    df["SOC"] = ((df["voltage_charger"] - V_min) / (V_max - V_min)) * 100
    df["SOC"] = df["SOC"].clip(0, 100)

    return df


def create_thermal_stress(df):
    df["thermal_stress"] = (
        df["temperature_battery"] +
        df["temperature_mosfet"] +
        df["temperature_resistor"]
    ) / 3

    return df


def create_soh(df):
    """
    Realistic SOH degradation based on cycle life
    """

    # Ensure cycle_index exists
    if "cycle_index" not in df.columns:
        df["cycle_index"] = df.index

    max_cycles = 1000  # assumed battery lifespan

    # Linear degradation model
    df["SOH"] = 100 - ((df["cycle_index"] / max_cycles) * 30)

    # Clamp between 70–100 (realistic range)
    df["SOH"] = df["SOH"].clip(70, 100)

    return df


def create_rul(df):
    """
    Realistic Remaining Useful Life
    """

    if "cycle_index" not in df.columns:
        df["cycle_index"] = df.index

    max_cycles = 1000  # assumed total life

    df["RUL"] = max_cycles - df["cycle_index"]

    df["RUL"] = df["RUL"].clip(0, max_cycles)

    return df