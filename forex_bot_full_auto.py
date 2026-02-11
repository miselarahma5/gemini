import os
import asyncio
import threading
import time
import random
from datetime import datetime
from dotenv import load_dotenv

# Set event loop before imports
asyncio.set_event_loop(asyncio.new_event_loop())

import MetaTrader5 as mt5
from telethon import TelegramClient, events
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# AI Sentiment Analysis
try:
    import google.generativeai as genai
    USE_GEMINI = True
except ImportError:
    print("⚠️  Google Gemini not installed, falling back to FinBERT")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch.nn.functional as F
    USE_GEMINI = False

load_dotenv()

# =====================================================
# CONFIGURATION
# =====================================================

class Config:
    # MT5 Settings
    MT5_PATH = os.getenv("MT5_PATH", "C:\\Program Files\\MetaTrader 5\\terminal64.exe")
    MT5_LOGIN = int(os.getenv("MT5_LOGIN"))
    MT5_PASSWORD = os.getenv("MT5_PASSWORD")
    MT5_SERVER = os.getenv("MT5_SERVER")
    
    # Trading Settings
    DEFAULT_LOT = float(os.getenv("DEFAULT_LOT_SIZE", "0.01"))
    TP_USD = float(os.getenv("TAKE_PROFIT_USD", "5"))
    SL_USD = float(os.getenv("STOP_LOSS_USD", "-5"))
    
    # Telegram Settings
    TG_API_ID = int(os.getenv("TG_API_ID"))
    TG_API_HASH = os.getenv("TG_API_HASH")
    TG_CHANNEL = os.getenv("TG_CHANNEL")
    
    # AI Settings
    MIN_SENTIMENT_SCORE = float(os.getenv("MIN_SENTIMENT_SCORE", "0.3"))
    
    # Gemini AI Settings
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    USE_GEMINI_AI = os.getenv("USE_GEMINI_AI", "true").lower() == "true"
    
    # Forex Factory Settings
    ENABLE_FOREX_FACTORY = os.getenv("ENABLE_FOREX_FACTORY", "true").lower() == "true"
    FF_CHECK_INTERVAL = int(os.getenv("FF_CHECK_INTERVAL", "60"))  # seconds


# =====================================================
# AI SENTIMENT ANALYZER
# =====================================================

class SentimentAnalyzer:
    """
    Menggunakan Google Gemini AI untuk analisis berita forex
    Gemini lebih pintar dalam memahami konteks trading
    """
    
    def __init__(self):
        print("🤖 Initializing AI Analyzer...")
        
        # Try to use Gemini first
        if Config.USE_GEMINI_AI and Config.GEMINI_API_KEY:
            try:
                genai.configure(api_key=Config.GEMINI_API_KEY)
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.use_gemini = True
                print("✅ Using Google Gemini AI")
            except Exception as e:
                print(f"⚠️  Gemini failed: {e}, falling back to FinBERT")
                self._init_finbert()
        else:
            print("⚠️  Gemini not configured, using FinBERT")
            self._init_finbert()
    
    def _init_finbert(self):
        """Initialize FinBERT as fallback"""
        print("📚 Loading FinBERT model...")
        self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        self.use_gemini = False
        print("✅ FinBERT Ready")
    
    def analyze(self, text):
        """
        Analisis berita dengan AI
        Returns: direction (BUY/SELL/None), confidence, reasoning
        """
        if self.use_gemini:
            return self._analyze_with_gemini(text)
        else:
            return self._analyze_with_finbert(text)
    
    def _analyze_with_gemini(self, text):
        """
        Analisis menggunakan Gemini AI
        Gemini memahami konteks forex dengan lebih baik
        """
        try:
            prompt = f"""You are a professional forex trading analyst. Analyze this news and determine if it's good or bad for the mentioned asset/currency.

NEWS:
{text}

TASK:
1. Identify the main asset/currency mentioned (Gold, USD, EUR, GBP, JPY, etc.)
2. Determine if this news is BULLISH (price likely to go UP) or BEARISH (price likely to go DOWN) for that asset
3. Give confidence score 0-100

IMPORTANT CONTEXT:
- For GOLD/XAU: Crisis/fear/uncertainty = BULLISH (safe-haven demand). Economic confidence/strong dollar = BEARISH.
- For USD: Strong US data/Fed hawkish = BULLISH. Weak data/Fed dovish = BEARISH.
- For EUR/GBP/etc: Strong economic data = BULLISH. Weak data = BEARISH.
- For JPY: Similar to Gold, safe-haven. Risk-off = BULLISH, risk-on = BEARISH.

RESPONSE FORMAT (JSON only):
{{
    "asset": "GOLD/USD/EUR/GBP/etc",
    "direction": "BUY/SELL",
    "confidence": 0-100,
    "reasoning": "brief explanation why this news is bullish/bearish for the asset"
}}

Respond ONLY with valid JSON, no other text."""

            response = self.model.generate_content(prompt)
            
            # Parse JSON response
            import json
            import re
            
            # Extract JSON from response
            response_text = response.text.strip()
            
            # Remove markdown code blocks if present
            response_text = re.sub(r'```json\s*', '', response_text)
            response_text = re.sub(r'```\s*$', '', response_text)
            
            result = json.loads(response_text)
            
            # Normalize confidence to 0-1
            confidence = result['confidence'] / 100.0
            
            # Check if meets minimum threshold
            if confidence < Config.MIN_SENTIMENT_SCORE:
                direction = None
            else:
                direction = result['direction']
            
            return {
                "direction": direction,
                "confidence": confidence,
                "asset": result.get('asset', 'UNKNOWN'),
                "reasoning": result.get('reasoning', ''),
                "sentiment_score": confidence if direction == "BUY" else -confidence,
                "ai_model": "Gemini"
            }
            
        except Exception as e:
            print(f"❌ Gemini Analysis Error: {e}")
            print(f"Response: {response.text if 'response' in locals() else 'No response'}")
            # Fallback to FinBERT
            return self._analyze_with_finbert(text)
    
    def _analyze_with_finbert(self, text):
        """
        Fallback analysis dengan FinBERT
        """
        try:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            outputs = self.finbert_model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]
            
            negative, neutral, positive = probs
            sentiment_score = float((positive - negative).detach())
            
            # Detect safe-haven assets
            text_lower = text.lower()
            is_safe_haven = any(word in text_lower for word in ['gold', 'xau', 'jpy', 'yen', 'chf', 'franc'])
            
            # Detect price action
            bullish_words = ['climbed', 'rallied', 'surged', 'jumped', 'soared', 'rose', 'gained', 'higher', 'up']
            bearish_words = ['dropped', 'fell', 'declined', 'plunged', 'slumped', 'weakened', 'lower', 'down']
            
            has_bullish = any(word in text_lower for word in bullish_words)
            has_bearish = any(word in text_lower for word in bearish_words)
            
            # Determine direction
            if has_bullish and not has_bearish:
                # Clear price up signal
                direction = "BUY"
                confidence = 0.8
            elif has_bearish and not has_bullish:
                # Clear price down signal
                direction = "SELL"
                confidence = 0.8
            else:
                # Use AI sentiment
                if is_safe_haven:
                    # Invert for safe-haven: negative sentiment = crisis = gold up
                    sentiment_score = -sentiment_score
                
                if abs(sentiment_score) < Config.MIN_SENTIMENT_SCORE:
                    direction = None
                    confidence = float(neutral.detach())
                elif sentiment_score > 0:
                    direction = "BUY"
                    confidence = abs(sentiment_score)
                else:
                    direction = "SELL"
                    confidence = abs(sentiment_score)
            
            reasoning = f"FinBERT analysis"
            if has_bullish:
                reasoning += " - Price action: UP"
            elif has_bearish:
                reasoning += " - Price action: DOWN"
            if is_safe_haven:
                reasoning += " - Safe-haven asset detected"
            
            return {
                "direction": direction,
                "confidence": confidence,
                "sentiment_score": sentiment_score,
                "reasoning": reasoning,
                "positive": float(positive.detach()),
                "neutral": float(neutral.detach()),
                "negative": float(negative.detach()),
                "ai_model": "FinBERT"
            }
            
        except Exception as e:
            print(f"❌ FinBERT Analysis Error: {e}")
            return None


# =====================================================
# CURRENCY DETECTOR
# =====================================================

class CurrencyDetector:
    """
    Deteksi currency dari text berita
    """
    
    CURRENCY_MAP = {
        "USD": "EURUSD",
        "EUR": "EURUSD", 
        "GBP": "GBPUSD",
        "JPY": "USDJPY",
        "AUD": "AUDUSD",
        "CAD": "USDCAD",
        "CHF": "USDCHF",
        "NZD": "NZDUSD",
        "GOLD": "XAUUSDc",
        "XAUUSD": "XAUUSDc",
        "XAU": "XAUUSDc"
    }
    
    @staticmethod
    def detect(text):
        """
        Deteksi currency dari text
        Returns: list of symbols
        """
        text_upper = text.upper()
        detected_symbols = []
        
        for currency, symbol in CurrencyDetector.CURRENCY_MAP.items():
            if currency in text_upper:
                if symbol not in detected_symbols:
                    detected_symbols.append(symbol)
        
        # Default ke EURUSD jika tidak ada yang terdeteksi
        if not detected_symbols:
            detected_symbols.append("EURUSD")
        
        return detected_symbols


# =====================================================
# TELEGRAM NEWS SCRAPER
# =====================================================

class TelegramNewsScraper:
    """
    Membaca berita dari channel Telegram menggunakan Telethon
    """
    
    def __init__(self, on_news_callback):
        self.client = TelegramClient(
            "trading_session",
            Config.TG_API_ID,
            Config.TG_API_HASH
        )
        self.on_news_callback = on_news_callback
        
        # Register event handler
        @self.client.on(events.NewMessage(chats=Config.TG_CHANNEL))
        async def handler(event):
            await self._handle_message(event)
    
    async def _handle_message(self, event):
        """Handle incoming message from Telegram"""
        text = event.message.text
        if not text:
            return
        
        print(f"\n📰 NEW TELEGRAM NEWS")
        print(f"Channel: {Config.TG_CHANNEL}")
        print(f"Text: {text[:100]}...")
        
        # Call the callback function
        if self.on_news_callback:
            self.on_news_callback(text, source="TELEGRAM")
    
    def start(self):
        """Start the Telegram client"""
        print("🔗 Connecting to Telegram...")
        self.client.start()
        print("✅ Telegram Connected")
    
    def run(self):
        """Run the client (blocking)"""
        self.client.run_until_disconnected()


# =====================================================
# FOREX FACTORY SCRAPER
# =====================================================

class ForexFactoryScraper:
    """
    Scrape high impact news dari Forex Factory
    """
    
    def __init__(self):
        if not Config.ENABLE_FOREX_FACTORY:
            return
        
        print("🌐 Initializing Forex Factory Scraper...")
        opt = Options()
        opt.add_argument("--headless=new")
        opt.add_argument("--disable-gpu")
        opt.add_argument("--no-sandbox")
        
        self.driver = webdriver.Chrome(options=opt)
        self.processed = set()
        print("✅ Forex Factory Ready")
    
    def get_high_impact_events(self):
        """
        Get high impact events from Forex Factory
        Returns: list of events
        """
        if not Config.ENABLE_FOREX_FACTORY:
            return []
        
        try:
            self.driver.get("https://www.forexfactory.com/calendar")
            time.sleep(3)
            
            soup = BeautifulSoup(self.driver.page_source, "html.parser")
            rows = soup.find_all("tr", class_="calendar__row")
            
            events = []
            
            for row in rows:
                try:
                    # Only high impact (red)
                    if "red" not in str(row):
                        continue
                    
                    currency = row.find("td", class_="calendar__currency")
                    event_name = row.find("td", class_="calendar__event")
                    actual = row.find("td", class_="calendar__actual")
                    forecast = row.find("td", class_="calendar__forecast")
                    
                    if not all([currency, event_name]):
                        continue
                    
                    currency_text = currency.text.strip()
                    event_text = event_name.text.strip()
                    actual_text = actual.text.strip() if actual else ""
                    forecast_text = forecast.text.strip() if forecast else ""
                    
                    event_id = f"{currency_text}{event_text}{actual_text}"
                    
                    if event_id in self.processed:
                        continue
                    
                    self.processed.add(event_id)
                    
                    events.append({
                        "currency": currency_text,
                        "event": event_text,
                        "actual": actual_text,
                        "forecast": forecast_text
                    })
                    
                except Exception as e:
                    continue
            
            return events
            
        except Exception as e:
            print(f"❌ Forex Factory Error: {e}")
            return []


# =====================================================
# MT5 TRADING ENGINE
# =====================================================

class MT5TradingEngine:
    """
    Handle semua operasi trading dengan MT5
    """
    
    def __init__(self):
        self.connected = False
        self.active_symbols = set()
    
    def connect(self):
        """Connect to MT5"""
        print("🔌 Connecting to MT5...")
        
        if not mt5.initialize(path=Config.MT5_PATH):
            print("❌ MT5 Initialize Failed")
            return False
        
        if not mt5.login(
            Config.MT5_LOGIN,
            password=Config.MT5_PASSWORD,
            server=Config.MT5_SERVER
        ):
            print("❌ MT5 Login Failed")
            return False
        
        self.connected = True
        print("✅ MT5 Connected")
        return True
    
    def find_symbol_variant(self, base_symbol):
        """
        Find the correct symbol name from common variants
        For example: XAUUSD, XAUUSDc, GOLD, etc.
        """
        # Common variants for each symbol
        variants = {
            "XAUUSDc": ["XAUUSDc", "XAUUSD", "GOLD", "XAUUSD."],
            "EURUSD": ["EURUSD", "EURUSDc", "EURUSD."],
            "GBPUSD": ["GBPUSD", "GBPUSDc", "GBPUSD."],
            "USDJPY": ["USDJPY", "USDJPYc", "USDJPY."],
            "AUDUSD": ["AUDUSD", "AUDUSDc", "AUDUSD."],
            "USDCAD": ["USDCAD", "USDCADc", "USDCAD."],
            "USDCHF": ["USDCHF", "USDCHFc", "USDCHF."],
            "NZDUSD": ["NZDUSD", "NZDUSDc", "NZDUSD."],
        }
        
        # Get variants for this symbol
        symbol_variants = variants.get(base_symbol, [base_symbol])
        
        # Try each variant
        for variant in symbol_variants:
            symbol_info = mt5.symbol_info(variant)
            if symbol_info is not None:
                return variant
        
        # If none found, return original
        return base_symbol
    
    def enable_symbol(self, symbol):
        """Enable symbol for trading"""
        # Find correct symbol variant
        correct_symbol = self.find_symbol_variant(symbol)
        
        if correct_symbol not in self.active_symbols:
            if mt5.symbol_select(correct_symbol, True):
                self.active_symbols.add(correct_symbol)
                print(f"✅ Symbol enabled: {correct_symbol}")
            else:
                print(f"⚠️  Could not enable: {correct_symbol}")
        
        return correct_symbol
    
    def get_filling_mode(self, symbol):
        """
        Get the correct filling mode for the symbol
        """
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return mt5.ORDER_FILLING_FOK
        
        # Check which filling modes are supported
        filling_modes = symbol_info.filling_mode
        
        # Try in order of preference: FOK -> IOC -> RETURN
        if filling_modes & 2:  # FOK
            return mt5.ORDER_FILLING_FOK
        elif filling_modes & 1:  # IOC
            return mt5.ORDER_FILLING_IOC
        else:  # RETURN
            return mt5.ORDER_FILLING_RETURN
    
    def open_trade(self, symbol, direction, lot_size=None):
        """
        Open a trade
        """
        if not self.connected:
            print("❌ MT5 not connected")
            return None
        
        # Find and enable correct symbol variant
        correct_symbol = self.enable_symbol(symbol)
        
        # Get symbol info
        symbol_info = mt5.symbol_info(correct_symbol)
        if symbol_info is None:
            print(f"❌ Symbol {correct_symbol} not found")
            print(f"💡 Available symbols: {[s for s in ['XAUUSD', 'XAUUSDc', 'GOLD'] if mt5.symbol_info(s)]}")
            return None
        
        # Check if symbol is visible
        if not symbol_info.visible:
            print(f"⚠️  Symbol {correct_symbol} not visible, enabling...")
            if not mt5.symbol_select(correct_symbol, True):
                print(f"❌ Failed to enable {correct_symbol}")
                return None
        
        # Get tick
        tick = mt5.symbol_info_tick(correct_symbol)
        if not tick:
            print(f"❌ Failed to get tick for {correct_symbol}")
            return None
        
        # Set lot size
        if lot_size is None:
            lot_size = Config.DEFAULT_LOT
        
        # Normalize lot size to symbol requirements
        lot_min = symbol_info.volume_min
        lot_max = symbol_info.volume_max
        lot_step = symbol_info.volume_step
        
        if lot_size < lot_min:
            lot_size = lot_min
            print(f"⚠️  Lot adjusted to minimum: {lot_size}")
        elif lot_size > lot_max:
            lot_size = lot_max
            print(f"⚠️  Lot adjusted to maximum: {lot_size}")
        
        # Round to nearest step
        lot_size = round(lot_size / lot_step) * lot_step
        
        # Determine price and type
        if direction == "BUY":
            price = tick.ask
            order_type = mt5.ORDER_TYPE_BUY
        else:
            price = tick.bid
            order_type = mt5.ORDER_TYPE_SELL
        
        # Get correct filling mode
        filling_mode = self.get_filling_mode(correct_symbol)
        
        print(f"📋 Order Details:")
        print(f"   Symbol: {correct_symbol}")
        print(f"   Direction: {direction}")
        print(f"   Volume: {lot_size}")
        print(f"   Price: {price}")
        print(f"   Filling Mode: {filling_mode}")
        
        # Create request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": correct_symbol,
            "volume": lot_size,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": 999888,
            "comment": f"AI_{direction}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }
        
        # Send order
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"✅ 🚀 TRADE OPENED: {direction} {correct_symbol} @ {price:.5f} | Lot: {lot_size}")
            return result
        else:
            print(f"❌ Trade Failed: [{result.retcode}] {result.comment}")
            
            # If still failing, try with different filling mode
            if result.retcode == 10030:  # Unsupported filling mode
                print("⚠️  Trying alternative filling modes...")
                
                for fm in [mt5.ORDER_FILLING_RETURN, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK]:
                    if fm != filling_mode:
                        request["type_filling"] = fm
                        print(f"   Trying filling mode: {fm}")
                        result = mt5.order_send(request)
                        if result.retcode == mt5.TRADE_RETCODE_DONE:
                            print(f"✅ 🚀 TRADE OPENED: {direction} {correct_symbol} @ {price:.5f} | Lot: {lot_size}")
                            return result
                        else:
                            print(f"   Failed: [{result.retcode}] {result.comment}")
                
                print(f"❌ All filling modes failed for {correct_symbol}")
                print(f"💡 Please check your broker supports this symbol")
            
            return None
    
    def close_trade(self, position):
        """Close a specific position"""
        tick = mt5.symbol_info_tick(position.symbol)
        if not tick:
            return False
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY,
            "position": position.ticket,
            "price": tick.bid if position.type == 0 else tick.ask,
            "deviation": 20,
        }
        
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"📴 Trade Closed: {position.symbol} | Profit: ${position.profit:.2f}")
            return True
        
        return False
    
    def monitor_positions(self):
        """Monitor and close positions based on TP/SL"""
        while True:
            try:
                positions = mt5.positions_get()
                
                if positions:
                    for pos in positions:
                        if pos.profit >= Config.TP_USD or pos.profit <= Config.SL_USD:
                            self.close_trade(pos)
                
                time.sleep(2)
            except Exception as e:
                print(f"❌ Monitor Error: {e}")
                time.sleep(5)
    
    def get_account_info(self):
        """Get account information"""
        return mt5.account_info()
    
    def get_positions(self):
        """Get all open positions"""
        return mt5.positions_get()


# =====================================================
# DASHBOARD
# =====================================================

class Dashboard:
    """
    Display live trading dashboard
    """
    
    def __init__(self, trading_engine):
        self.trading_engine = trading_engine
    
    def run(self):
        """Run dashboard in loop"""
        while True:
            try:
                acc = self.trading_engine.get_account_info()
                pos = self.trading_engine.get_positions()
                
                os.system("cls" if os.name == "nt" else "clear")
                
                print("=" * 50)
                print("📊 FOREX BOT - LIVE DASHBOARD")
                print("=" * 50)
                print(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print("=" * 50)
                
                if acc:
                    print(f"💰 Balance : ${acc.balance:.2f}")
                    print(f"📈 Equity  : ${acc.equity:.2f}")
                    print(f"💵 Profit  : ${acc.profit:.2f}")
                
                if pos:
                    floating = sum(p.profit for p in pos)
                    print(f"🔄 Floating: ${floating:.2f}")
                    print(f"📊 Trades : {len(pos)}")
                    print("-" * 50)
                    for p in pos:
                        direction = "BUY" if p.type == 0 else "SELL"
                        print(f"  {p.symbol} {direction} | Profit: ${p.profit:.2f}")
                else:
                    print("📊 Trades : 0")
                
                print("=" * 50)
                
                time.sleep(30)
            except Exception as e:
                print(f"❌ Dashboard Error: {e}")
                time.sleep(30)


# =====================================================
# MAIN TRADING BOT
# =====================================================

class ForexTradingBot:
    """
    Main trading bot with AI sentiment analysis
    """
    
    def __init__(self):
        self.ai_analyzer = SentimentAnalyzer()
        self.trading_engine = MT5TradingEngine()
        self.forex_factory = ForexFactoryScraper() if Config.ENABLE_FOREX_FACTORY else None
        self.telegram_scraper = None
        self.last_ff_check = 0
    
    def on_news_received(self, text, source="UNKNOWN"):
        """
        Callback when news is received
        """
        print(f"\n{'='*60}")
        print(f"📰 NEW {source} NEWS")
        print(f"{'='*60}")
        print(f"{text[:300]}{'...' if len(text) > 300 else ''}")
        print(f"{'='*60}")
        
        # AI Analysis
        print(f"🤖 Analyzing with AI ({self.ai_analyzer.model.__class__.__name__ if hasattr(self.ai_analyzer, 'model') else 'FinBERT'})...")
        sentiment_result = self.ai_analyzer.analyze(text)
        
        if not sentiment_result:
            print("❌ AI analysis failed")
            return
        
        # Display analysis results
        print(f"\n{'='*60}")
        print(f"🧠 AI ANALYSIS RESULT")
        print(f"{'='*60}")
        print(f"🤖 Model: {sentiment_result.get('ai_model', 'Unknown')}")
        
        if 'asset' in sentiment_result:
            print(f"💱 Asset: {sentiment_result['asset']}")
        
        if 'reasoning' in sentiment_result:
            print(f"💡 Reasoning: {sentiment_result['reasoning']}")
        
        print(f"\n📊 Analysis:")
        print(f"   Direction : {sentiment_result['direction']}")
        print(f"   Confidence: {sentiment_result['confidence']:.1%}")
        print(f"   Score     : {sentiment_result.get('sentiment_score', 0):.3f}")
        
        if 'positive' in sentiment_result:
            print(f"\n📈 Raw Probabilities:")
            print(f"   Positive: {sentiment_result['positive']:.3f}")
            print(f"   Neutral : {sentiment_result['neutral']:.3f}")
            print(f"   Negative: {sentiment_result['negative']:.3f}")
        
        print(f"{'='*60}")
        
        # Check if signal is strong enough
        if sentiment_result['direction'] is None:
            print(f"\n⚠️  Signal too weak - SKIPPING trade")
            print(f"   Confidence {sentiment_result['confidence']:.1%} < threshold {Config.MIN_SENTIMENT_SCORE:.1%}")
            return
        
        # Detect currencies
        symbols = CurrencyDetector.detect(text)
        print(f"\n💱 Detected Trading Symbols: {', '.join(symbols)}")
        
        # Execute trades
        print(f"\n{'='*60}")
        print(f"🚀 EXECUTING TRADES")
        print(f"{'='*60}")
        
        for symbol in symbols:
            print(f"\n📍 Symbol: {symbol}")
            self.trading_engine.open_trade(
                symbol=symbol,
                direction=sentiment_result['direction']
            )
        
        print(f"\n{'='*60}\n")
    
    def check_forex_factory(self):
        """Check Forex Factory for high impact news"""
        if not Config.ENABLE_FOREX_FACTORY:
            return
        
        current_time = time.time()
        if current_time - self.last_ff_check < Config.FF_CHECK_INTERVAL:
            return
        
        self.last_ff_check = current_time
        
        print("\n🌐 Checking Forex Factory...")
        events = self.forex_factory.get_high_impact_events()
        
        for event in events:
            news_text = f"{event['currency']} {event['event']} Actual: {event['actual']} Forecast: {event['forecast']}"
            self.on_news_received(news_text, source="FOREX_FACTORY")
    
    def start(self):
        """Start the bot"""
        print("\n" + "="*50)
        print("🚀 FOREX TRADING BOT WITH AI")
        print("="*50 + "\n")
        
        # Connect to MT5
        if not self.trading_engine.connect():
            print("❌ Failed to connect to MT5")
            return
        
        # Start position monitoring
        print("👀 Starting position monitor...")
        threading.Thread(target=self.trading_engine.monitor_positions, daemon=True).start()
        
        # Start dashboard
        print("📊 Starting dashboard...")
        dashboard = Dashboard(self.trading_engine)
        threading.Thread(target=dashboard.run, daemon=True).start()
        
        # Start Forex Factory checker if enabled
        if Config.ENABLE_FOREX_FACTORY:
            def ff_loop():
                while True:
                    self.check_forex_factory()
                    time.sleep(10)
            
            print("🌐 Starting Forex Factory monitor...")
            threading.Thread(target=ff_loop, daemon=True).start()
        
        # Start Telegram
        print("📱 Starting Telegram monitor...")
        self.telegram_scraper = TelegramNewsScraper(self.on_news_received)
        self.telegram_scraper.start()
        
        print("\n✅ BOT IS RUNNING!")
        print("="*50 + "\n")
        
        # Run Telegram (blocking)
        self.telegram_scraper.run()


# =====================================================
# MAIN ENTRY POINT
# =====================================================

if __name__ == "__main__":
    try:
        bot = ForexTradingBot()
        bot.start()
    except KeyboardInterrupt:
        print("\n\n👋 Bot stopped by user")
    except Exception as e:
        print(f"\n\n❌ Fatal Error: {e}")
        import traceback
        traceback.print_exc()