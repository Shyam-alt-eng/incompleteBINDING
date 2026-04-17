import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Beaker, Trophy, Search, Download, AlertCircle, FastForward, ChevronDown } from 'lucide-react';
import './index.css';

const API_BASE_URL = "http://localhost:8000";

function App() {
  const [sequence, setSequence] = useState("");
  const [proteins, setProteins] = useState([]);
  const [searchTerm, setSearchTerm] = useState("");
  const [loading, setLoading] = useState(false);
  const [leaderboard, setLeaderboard] = useState(null);
  const [error, setError] = useState(null);
  const [showDropdown, setShowDropdown] = useState(false);
  const [copiedId, setCopiedId] = useState(null);

  const copyToClipboard = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  // Fetch proteins on component mount
  useEffect(() => {
    const fetchProteins = async () => {
      try {
        const response = await axios.get(`${API_BASE_URL}/proteins`);
        setProteins(response.data);
      } catch (err) {
        console.error("Failed to fetch proteins", err);
      }
    };
    fetchProteins();
  }, []);

  const handlePredict = async () => {
    if (!sequence) {
      setError("Please select a protein or enter a sequence.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await axios.post(`${API_BASE_URL}/rank`, {
        sequence: sequence,
        top_n: 15,
        model_type: "ensemble"
      });
      setLeaderboard(response.data.leaderboard);
    } catch (err) {
      setError("Failed to reach the API. Make sure the backend is running at localhost:8000.");
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const selectProtein = (p) => {
    setSequence(p.Sequence);
    setSearchTerm(p.Gene_Name);
    setShowDropdown(false);
  };

  const filteredProteins = proteins.filter(p => 
    p.Gene_Name.toLowerCase().includes(searchTerm.toLowerCase())
  ).slice(0, 100); // Limit display for performance

  return (
    <div className="dashboard-container">
      {/* Header */}
      <header className="header">
        <div className="title-group">
          <h1><Beaker size={40} /> LigBind Discovery</h1>
          <p style={{color: 'var(--text-muted)'}}>Professional Drug-Target Affinity Leaderboard</p>
        </div>
        <div style={{display: 'flex', gap: '1rem'}}>
          <div className="glass px-4 py-2 text-primary font-bold border-primary">
            Dataset: Davis (433 Targets)
          </div>
        </div>
      </header>

      <div className="main-grid">
        {/* Left Column: Input */}
        <section className="input-section">
          <div className="glass-card">
            <h2 style={{fontSize: '1.25rem', marginBottom: '1.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem'}}>
              <Search size={20} /> Target Selection
            </h2>
            
            <div className="input-group" style={{position: 'relative'}}>
              <label className="label">Select Protein (Gene Name)</label>
              <div 
                className="glass" 
                style={{display: 'flex', alignItems: 'center', padding: '0 1rem', cursor: 'pointer'}}
                onClick={() => setShowDropdown(!showDropdown)}
              >
                <input 
                  type="text"
                  placeholder="Search proteins (e.g., ABL1, EGFR...)"
                  value={searchTerm}
                  onChange={(e) => {setSearchTerm(e.target.value); setShowDropdown(true);}}
                  style={{background: 'none', border: 'none', color: 'white', padding: '0.75rem 0', width: '100%', outline: 'none'}}
                />
                <ChevronDown size={18} className="text-gray-500" />
              </div>
              
              {showDropdown && filteredProteins.length > 0 && (
                <div className="glass" style={{position: 'absolute', top: '100%', left: 0, right: 0, zIndex: 100, maxHeight: '300px', overflowY: 'auto', marginTop: '5px'}}>
                  {filteredProteins.map((p, idx) => (
                    <div 
                      key={idx}
                      className="leaderboard-row"
                      style={{padding: '0.75rem 1rem', cursor: 'pointer', borderBottom: '1px solid rgba(255,255,255,0.05)'}}
                      onClick={() => selectProtein(p)}
                    >
                      {p.Gene_Name}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="input-group">
              <label className="label">Protein Sequence (Auto-filled)</label>
              <textarea 
                placeholder="Protein sequence will appear here..."
                value={sequence}
                onChange={(e) => setSequence(e.target.value)}
                style={{height: '150px'}}
              />
            </div>

            <button 
              onClick={handlePredict}
              disabled={loading}
              className="btn-primary"
            >
              {loading ? "RANKING DRUGS..." : "GENERATE LEADERBOARD"}
            </button>
          </div>

          {error && (
            <div style={{marginTop: '1rem', padding: '1rem', background: 'rgba(239, 68, 68, 0.1)', border: '1px solid rgba(239, 68, 68, 0.5)', borderRadius: '0.5rem', display: 'flex', gap: '0.75rem'}}>
              <AlertCircle style={{color: '#ef4444', flexShrink: 0}} />
              <p style={{fontSize: '0.875rem'}}>{error}</p>
            </div>
          )}
        </section>

        {/* Right Column: Leaderboard */}
        <section className="results-section">
          {leaderboard ? (
            <div className="glass-card">
              <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem'}}>
                <h2 style={{fontSize: '1.5rem', display: 'flex', alignItems: 'center', gap: '0.75rem'}}>
                  <Trophy style={{color: '#fbbf24'}} /> Interaction Leaderboard
                </h2>
                <div style={{textAlign: 'right'}}>
                  <p style={{fontSize: '0.75rem', color: 'var(--text-muted)'}}>TARGET</p>
                  <p style={{fontWeight: 'bold', color: 'var(--primary)'}}>{searchTerm || "Custom Target"}</p>
                </div>
              </div>
              
              <div style={{overflowX: 'auto'}}>
                <table className="leaderboard-table">
                  <thead>
                    <tr>
                      <th>RANK</th>
                      <th>DRUG CANDIDATE</th>
                      <th>pKd (ABS)</th>
                      <th>BINDING AFFINITY</th>
                    </tr>
                  </thead>
                  <tbody>
                    {leaderboard.map((item, index) => (
                      <tr key={index} className="leaderboard-row">
                        <td className={`rank-pill ${index < 3 ? 'rank-top' : ''}`}>
                          #{index + 1}
                        </td>
                        <td>
                          <div style={{display: 'flex', alignItems: 'center', gap: '0.5rem'}}>
                            <div style={{fontWeight: 600}}>Drug {item.Drug_Index}</div>
                            <button 
                              onClick={() => copyToClipboard(item.SMILES, index)}
                              style={{background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', display: 'flex', alignItems: 'center'}}
                              title="Copy SMILES"
                            >
                              {copiedId === index ? <span style={{fontSize: '10px', color: 'var(--primary)'}}>Copied!</span> : <Download size={12} style={{transform: 'rotate(180deg)'}} />}
                            </button>
                          </div>
                          <div style={{fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'monospace', maxWidth: '140px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'}}>
                            {item.SMILES}
                          </div>
                        </td>
                        <td style={{fontFamily: 'monospace', color: 'var(--text-muted)'}}>
                          {item.display_pkd}
                        </td>
                        <td style={{width: '250px'}}>
                          <div style={{display: 'flex', alignItems: 'center', gap: '1rem'}}>
                            <div className="meter-bg" style={{flex: 1}}>
                              <div 
                                className="meter-fill"
                                style={{ width: `${item.score_percentage}%` }}
                              />
                            </div>
                            <span style={{fontWeight: 'bold', fontSize: '0.875rem', color: 'var(--primary)', minWidth: '50px'}}>
                              {item.score_percentage}%
                            </span>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="empty-state">
              <FastForward size={48} style={{opacity: 0.1, marginBottom: '1rem'}} />
              <h3 style={{fontSize: '1.25rem', color: 'var(--text-muted)'}}>Awaiting Interaction Data</h3>
              <p style={{color: 'rgba(255,255,255,0.3)', marginTop: '0.5rem'}}>Select a protein from the dropdown to start the simulation.</p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

export default App;
