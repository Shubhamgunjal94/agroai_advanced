import requests

def get_weather(city):
    """Fetch current conditions via Open-Meteo geocoding + forecast APIs."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name":city,"count":1,"language":"en","format":"json"},timeout=15)
    geo.raise_for_status()
    results=geo.json().get("results",[])
    if not results:
        raise ValueError("Location not found. Check the spelling or try a nearby city.")
    place=results[0]
    params={"latitude":place["latitude"],"longitude":place["longitude"],
            "current":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "daily":"temperature_2m_max,temperature_2m_min,precipitation_sum",
            "forecast_days":5,"timezone":"auto"}
    resp=requests.get("https://api.open-meteo.com/v1/forecast",params=params,timeout=15)
    resp.raise_for_status()
    return place,resp.json()
