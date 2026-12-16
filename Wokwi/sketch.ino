/*
  Smart Kitchen node - ESP32 (Wokwi)
  Sensors : DHT22 (GPIO15), gas sensor emulated by potentiometer (GPIO34),
            PIR (GPIO27), fridge door switch (GPIO13, INPUT_PULLUP: LOW=closed, HIGH=open)
  Outputs : fan LED (GPIO4), light LED (GPIO18), buzzer (GPIO2)
  MQTT    : broker.hivemq.com:1883
            home/kitchen/sensor/telemetry  (every 3 s)
            home/kitchen/alert/critical    (on hazard events)
*/
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "DHT.h"

// ---------- pins ----------
#define PIN_DHT    15
#define PIN_GAS    34
#define PIN_PIR    27
#define PIN_DOOR   13
#define PIN_FAN     4
#define PIN_LIGHT  18
#define PIN_BUZZER  2

// ---------- thresholds (see Table "Edge control rules") ----------
const int   GAS_HAZARD_PPM   = 1500;   // R1
const int   GAS_RELEASE_PPM  = 1200;   // R3 (hysteresis)
const float TEMP_HAZARD_C    = 45.0;   // R2
const float TEMP_RELEASE_C   = 42.0;   // R3
const unsigned long LIGHT_HOLD_MS = 30000;  // R4
const unsigned long DOOR_LIMIT_MS = 7000;   // R5
const unsigned long TELEMETRY_MS  = 3000;   // R6
const unsigned long GAS_READ_MS   = 1000;

// ---------- network ----------
const char* WIFI_SSID = "Wokwi-GUEST";
const char* MQTT_HOST = "broker.hivemq.com";
const int   MQTT_PORT = 1883;
const char* TOPIC_TELE  = "home/kitchen/sensor/telemetry";
const char* TOPIC_ALERT = "home/kitchen/alert/critical";
const char* DEVICE_ID   = "kitchen_esp32_node1";

DHT dht(PIN_DHT, DHT22);
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

// ---------- state ----------
float temperature = 24.0, humidity = 48.0;
int   gasPpm = 350;
bool  motion = false, fridgeOpen = false;
bool  fanOn = false, lightOn = false, buzzerOn = false;
bool  prevGasHazard = false, prevHeatHazard = false, prevDoorAlarm = false;
unsigned long lastGas = 0, lastTele = 0, lastReconnect = 0;
unsigned long lightOffAt = 0, doorOpenSince = 0;

void publishAlert(const char* type) {
  StaticJsonDocument<256> doc;
  doc["device"] = DEVICE_ID;
  doc["alert"] = type;
  doc["gas_level_ppm"] = gasPpm;
  doc["temperature"] = temperature;
  doc["edge_actions"] = String(fanOn ? "FAN_ON_" : "FAN_OFF_") + (buzzerOn ? "BUZZER_ACTIVE" : "BUZZER_OFF");
  char buf[256];
  size_t n = serializeJson(doc, buf);
  Serial.print("ALERT  "); Serial.println(buf);
  if (mqtt.connected()) mqtt.publish(TOPIC_ALERT, (const uint8_t*)buf, n, false);
}

void publishTelemetry() {
  StaticJsonDocument<384> doc;
  doc["device"] = DEVICE_ID;
  JsonObject m = doc.createNestedObject("metrics");
  m["temperature"] = round(temperature * 10) / 10.0;
  m["humidity"] = round(humidity * 10) / 10.0;
  m["gas_ppm"] = gasPpm;
  m["motion"] = motion;
  m["fridge_open"] = fridgeOpen;
  JsonObject a = doc.createNestedObject("actuators");
  a["fan_active"] = fanOn;
  a["light_active"] = lightOn;
  a["buzzer_active"] = buzzerOn;
  char buf[384];
  size_t n = serializeJson(doc, buf);
  Serial.println(buf);
  if (mqtt.connected()) mqtt.publish(TOPIC_TELE, (const uint8_t*)buf, n, false);
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, "", 6);
  Serial.print("Connecting to Wi-Fi");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) { delay(250); Serial.print("."); }
  Serial.println(WiFi.status() == WL_CONNECTED ? " connected" : " FAILED (edge logic still works)");
}

// non-blocking MQTT reconnect: edge safety logic never waits for the network
void maintainMqtt(unsigned long now) {
  if (mqtt.connected()) { mqtt.loop(); return; }
  if (WiFi.status() != WL_CONNECTED) return;
  if (now - lastReconnect < 5000) return;
  lastReconnect = now;
  String cid = String(DEVICE_ID) + "_" + String((uint32_t)esp_random(), HEX);
  Serial.print("MQTT connect... ");
  Serial.println(mqtt.connect(cid.c_str()) ? "ok" : "failed");
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_PIR, INPUT);
  pinMode(PIN_DOOR, INPUT_PULLUP);
  pinMode(PIN_FAN, OUTPUT);
  pinMode(PIN_LIGHT, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);
  dht.begin();
  connectWifi();
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(512);
}

void loop() {
  unsigned long now = millis();
  maintainMqtt(now);

  // ---- 1) read inputs ----
  if (now - lastGas >= GAS_READ_MS) {                // potentiometer 0..4095 -> 200..5000 ppm
    lastGas = now;
    gasPpm = map(analogRead(PIN_GAS), 0, 4095, 200, 5000);
  }
  motion = (digitalRead(PIN_PIR) == HIGH);
  fridgeOpen = (digitalRead(PIN_DOOR) == HIGH);       // HIGH = open

  if (fridgeOpen) { if (doorOpenSince == 0) doorOpenSince = now; }
  else doorOpenSince = 0;
  bool doorAlarm = (doorOpenSince != 0 && now - doorOpenSince > DOOR_LIMIT_MS);   // R5

  // ---- 2) edge control rules ----
  bool gasHazard  = gasPpm > GAS_HAZARD_PPM;          // R1
  bool heatHazard = temperature > TEMP_HAZARD_C;      // R2
  bool hazard = gasHazard || heatHazard;

  if (hazard) fanOn = true;
  else if (gasPpm < GAS_RELEASE_PPM && temperature < TEMP_RELEASE_C) fanOn = false;   // R3

  if (motion) lightOffAt = now + LIGHT_HOLD_MS;       // R4
  lightOn = (now < lightOffAt);

  buzzerOn = hazard || doorAlarm;

  digitalWrite(PIN_FAN, fanOn);
  digitalWrite(PIN_LIGHT, lightOn);
  digitalWrite(PIN_BUZZER, buzzerOn);

  // ---- 3) event-driven alerts (sent once when the condition appears) ----
  if (gasHazard && !prevGasHazard)   publishAlert("CRITICAL_GAS_LEAK");
  if (heatHazard && !prevHeatHazard) publishAlert("HIGH_TEMPERATURE");
  if (doorAlarm && !prevDoorAlarm)   publishAlert("FRIDGE_DOOR_OPEN");
  prevGasHazard = gasHazard; prevHeatHazard = heatHazard; prevDoorAlarm = doorAlarm;

  // ---- 4) periodic telemetry (R6) ----
  if (now - lastTele >= TELEMETRY_MS) {
    lastTele = now;
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t)) temperature = t;                   // keep previous value on read error
    if (!isnan(h)) humidity = h;
    publishTelemetry();
  }
}
