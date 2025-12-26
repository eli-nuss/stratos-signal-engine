import json
import os

# Descriptions mapping
DESCRIPTIONS = {
    "ASTI": "ASTI Corporation engages in the manufacture and sale of electrical equipment for cars in Japan, including automotive electronics, home electronics, and communication control equipment.",
    "AMPGW": "AmpliTech Group, Inc. designs, develops, and manufactures custom and standard state-of-the-art RF components for Commercial, SATCOM, Space, and Military markets.",
    "BAYA": "Bayview Acquisition Corp is a blank check company (SPAC) formed for the purpose of effecting a merger, share exchange, asset acquisition, share purchase, reorganization, or similar business combination.",
    "EQ": "Equillium, Inc. is a clinical-stage biotechnology company leveraging a deep understanding of immunobiology to develop novel therapeutics to treat severe autoimmune and inflammatory disorders.",
    "IROHR": "Iron Horse Acquisitions Corp. is a special purpose acquisition company (SPAC) focused on identifying target companies in the media, entertainment, and content creation sectors.",
    "ADV": "Advantage Solutions Inc. is a leading provider of outsourced sales and marketing solutions to consumer goods companies and retailers, helping drive demand and sales.",
    "FSEC": "Fidelity Investment Grade Securitized ETF is an exchange-traded fund that seeks to provide a high level of current income by investing primarily in investment-grade securitized debt securities.",
    "GLSI": "Greenwich LifeSciences, Inc. is a clinical-stage biopharmaceutical company focused on the development of GP2, an immunotherapy to prevent breast cancer recurrences.",
    "GOODO": "Good Works Acquisition Corp. is a blank check company (SPAC) organized for the purpose of effecting a merger, capital stock exchange, asset acquisition, stock purchase, or reorganization.",
    "MYNZ": "Mainz Biomed N.V. is a molecular genetics diagnostic company focused on the development and commercialization of diagnostic tests for early cancer detection.",
    "ALTS": "Alta Equipment Group Inc. owns and operates one of the largest integrated equipment dealership platforms in the U.S., providing sales, rental, and service for industrial and construction equipment."
}

def inject_descriptions():
    input_path = "/home/ubuntu/stratos-dashboard/client/public/data/signals.json"
    
    try:
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        signals = data['signals']
        updated_count = 0
        
        for signal in signals:
            symbol = signal['symbol']
            # Check if we have a description for this symbol
            if symbol in DESCRIPTIONS:
                signal['description'] = DESCRIPTIONS[symbol]
                updated_count += 1
            else:
                # Default description if not found
                if signal.get('sector') == 'Crypto':
                    signal['description'] = f"{signal.get('name', symbol)} is a digital asset/cryptocurrency token."
                elif signal.get('sector') == 'Equity':
                    signal['description'] = f"{signal.get('name', symbol)} is a publicly traded company."
                else:
                    signal['description'] = "No detailed company description available."
        
        # Save updated JSON
        with open(input_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Successfully injected {updated_count} specific descriptions into signals.json")
        
    except Exception as e:
        print(f"Error updating descriptions: {e}")

if __name__ == "__main__":
    inject_descriptions()
