// File: src/components/fairness/BeforeAfterComparison.js
// This is a NEW component you need to create

import React, { useState, useEffect } from 'react';
import { AlertCircle, Loader, ChevronDown, ChevronUp } from 'lucide-react';
import APIService from '../../services/apiService';
import ComparisonBarChart from './ComparisonBarChart';
import FairnessRadarChart from './FairnessRadarChart';

const BeforeAfterComparison = ({ analysisId, strategyName }) => {
  const [comparisonData, setComparisonData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [retryCount, setRetryCount] = useState(0);
  const [expandedGroups, setExpandedGroups] = useState({});

  useEffect(() => {
    const fetchComparisonData = async () => {
      setLoading(true);
      setError(null);

      try {
        console.log(`Fetching comparison data for strategy: ${strategyName}`);

        // Validate inputs
        if (!analysisId || !strategyName) {
          throw new Error('Missing analysisId or strategyName');
        }

        // Fetch data from API
        const response = await APIService.getBeforeAfterComparison(analysisId, strategyName);

        // Validate response structure
        if (!response) {
          throw new Error('Empty response from server');
        }

        if (!response.fairnessMetrics) {
          throw new Error('Missing fairnessMetrics in response');
        }

        if (!response.performance) {
          throw new Error('Missing performance data in response');
        }

        if (!response.groupComparisons) {
          console.warn('No group comparisons in response, using empty object');
          response.groupComparisons = {};
        }

        console.log('Comparison data loaded successfully:', response);
        setComparisonData(response);
        setRetryCount(0);

      } catch (err) {
        console.error('Error fetching comparison data:', err);
        
        const errorMessage = err.message || 'Failed to load comparison data';
        const statusCode = err.status ? ` (Error ${err.status})` : '';
        
        setError(`${errorMessage}${statusCode}`);

        // Auto-retry once after 2 seconds if network error
        if (!err.status && retryCount < 1) {
          console.log('Retrying comparison data fetch...');
          setRetryCount(retryCount + 1);
          setTimeout(() => {
            setLoading(true);
          }, 2000);
        }
      } finally {
        setLoading(false);
      }
    };

    fetchComparisonData();
  }, [analysisId, strategyName, retryCount]);

  // Loading State
  if (loading) {
    return (
      <div className="p-8 text-center">
        <div className="inline-flex items-center justify-center">
          <Loader className="w-6 h-6 animate-spin text-blue-500 mr-3" />
          <p className="text-gray-700 dark:text-gray-300">Loading comparison data...</p>
        </div>
      </div>
    );
  }

  // Error State
  if (error) {
    return (
      <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-6">
        <div className="flex items-start">
          <AlertCircle className="w-6 h-6 text-red-600 dark:text-red-400 mt-1 mr-4 flex-shrink-0" />
          <div>
            <h3 className="text-lg font-semibold text-red-800 dark:text-red-400 mb-2">
              Error Loading Comparison Data
            </h3>
            <p className="text-red-700 dark:text-red-300 mb-4">
              {error}
            </p>
            <p className="text-sm text-red-600 dark:text-red-400 mb-4">
              <strong>Strategy:</strong> {strategyName}
            </p>
            <button
              onClick={() => setRetryCount(retryCount + 1)}
              className="px-4 py-2 bg-red-600 hover:bg-red-700 text-white rounded-lg transition-colors"
            >
              Try Again
            </button>
            
            <div className="mt-4 p-3 bg-red-100 dark:bg-red-900/40 rounded text-sm">
              <p className="font-semibold text-red-800 dark:text-red-300 mb-2">Troubleshooting:</p>
              <ul className="list-disc list-inside text-red-700 dark:text-red-400 space-y-1">
                <li>Ensure analysis completed successfully</li>
                <li>Check if strategy name is correct</li>
                <li>Verify backend service is running</li>
                <li>Check browser console for more details</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // No Data State
  if (!comparisonData) {
    return (
      <div className="p-6 text-center">
        <p className="text-gray-500 dark:text-gray-400">
          No comparison data available for this strategy
        </p>
      </div>
    );
  }

  // Helper function to toggle group expansion
  const toggleGroupExpansion = (groupKey) => {
    setExpandedGroups(prev => ({
      ...prev,
      [groupKey]: !prev[groupKey]
    }));
  };

  // Success State - Render comparison data
  return (
    <div className="space-y-6">
      {/* Strategy Title */}
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow-sm border border-gray-200 dark:border-gray-700 p-6">
        <h2 className="text-2xl font-bold text-gray-900 dark:text-white">
          {strategyName}
        </h2>
        <p className="text-sm text-gray-600 dark:text-gray-400 mt-1">
          Before and After Comparison Analysis
        </p>
      </div>

      {/* Fairness Metrics Section */}
      {comparisonData.fairnessMetrics && (
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow-sm border border-gray-200 dark:border-gray-700 p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-6">
            Overall Fairness Score Improvement
          </h3>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
            <div className="bg-red-50 dark:bg-red-900/20 rounded-lg p-6 border border-red-200 dark:border-red-800">
              <p className="text-sm text-gray-600 dark:text-gray-400 mb-2">Before Mitigation</p>
              <p className="text-4xl font-bold text-red-600 dark:text-red-400">
                {comparisonData.fairnessMetrics.overallScoreBefore}%
              </p>
            </div>

            <div className="flex items-center justify-center">
              <div className="text-center">
                <p className="text-lg font-bold text-blue-600 dark:text-blue-400 mb-1">
                  +{comparisonData.fairnessMetrics.overallScoreAfter - comparisonData.fairnessMetrics.overallScoreBefore}%
                </p>
                <p className="text-xs text-gray-600 dark:text-gray-400">Improvement</p>
              </div>
            </div>

            <div className="bg-green-50 dark:bg-green-900/20 rounded-lg p-6 border border-green-200 dark:border-green-800">
              <p className="text-sm text-gray-600 dark:text-gray-400 mb-2">After Mitigation</p>
              <p className="text-4xl font-bold text-green-600 dark:text-green-400">
                {comparisonData.fairnessMetrics.overallScoreAfter}%
              </p>
            </div>
          </div>

          {/* Radar Chart */}
          <div className="bg-gray-50 dark:bg-gray-900/50 rounded-lg p-4">
            <FairnessRadarChart data={comparisonData.fairnessMetrics} />
          </div>
        </div>
      )}

      {/* Performance Metrics Section */}
      {comparisonData.performance && (
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow-sm border border-gray-200 dark:border-gray-700 p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-6">
            Model Performance Metrics
          </h3>
          
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {['accuracy', 'precision', 'recall', 'f1'].map(metric => {
              const before = comparisonData.performance.before[metric] || 0;
              const after = comparisonData.performance.after[metric] || 0;
              const change = after - before;

              return (
                <div key={metric} className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                  <p className="text-sm text-gray-600 dark:text-gray-400 capitalize mb-3 font-semibold">
                    {metric === 'f1' ? 'F1 Score' : metric}
                  </p>
                  
                  <div className="space-y-2">
                    <div className="flex justify-between items-center">
                      <span className="text-xs text-gray-600 dark:text-gray-400">Before:</span>
                      <span className="text-sm font-bold text-red-600 dark:text-red-400">
                        {before.toFixed(2)}%
                      </span>
                    </div>

                    <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                      <div
                        className="bg-red-500 h-2 rounded-full"
                        style={{ width: `${Math.max(0, Math.min(100, before))}%` }}
                      />
                    </div>
                  </div>

                  <div className="space-y-2 mt-4 pt-4 border-t border-gray-200 dark:border-gray-700">
                    <div className="flex justify-between items-center">
                      <span className="text-xs text-gray-600 dark:text-gray-400">After:</span>
                      <span className="text-sm font-bold text-green-600 dark:text-green-400">
                        {after.toFixed(2)}%
                      </span>
                    </div>

                    <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                      <div
                        className="bg-green-500 h-2 rounded-full"
                        style={{ width: `${Math.max(0, Math.min(100, after))}%` }}
                      />
                    </div>
                  </div>

                  <div className={`text-sm font-semibold mt-4 pt-4 border-t border-gray-200 dark:border-gray-700 ${
                    change >= 0
                      ? 'text-green-600 dark:text-green-400'
                      : 'text-red-600 dark:text-red-400'
                  }`}>
                    {change >= 0 ? '+' : ''}{change.toFixed(2)}%
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Group Comparisons Section */}
      {comparisonData.groupComparisons && Object.keys(comparisonData.groupComparisons).length > 0 && (
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow-sm border border-gray-200 dark:border-gray-700 p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-6">
            Group-wise Positive Prediction Rates
          </h3>

          {Object.entries(comparisonData.groupComparisons).map(([attrName, groupComp]) => (
            <div key={attrName} className="mb-8 pb-8 border-b border-gray-200 dark:border-gray-700 last:border-b-0 last:mb-0 last:pb-0">
              {/* Attribute Title */}
              <div className="flex items-center justify-between mb-4 cursor-pointer" onClick={() => toggleGroupExpansion(attrName)}>
                <h4 className="font-semibold text-gray-900 dark:text-white capitalize text-lg">
                  {attrName.replace(/_/g, ' ')}
                </h4>
                {expandedGroups[attrName] ? (
                  <ChevronUp className="w-5 h-5 text-gray-500" />
                ) : (
                  <ChevronDown className="w-5 h-5 text-gray-500" />
                )}
              </div>

              {/* Bar Chart */}
              {expandedGroups[attrName] !== false && (
                <div className="bg-gray-50 dark:bg-gray-900/50 rounded-lg p-4 mb-4">
                  <ComparisonBarChart data={groupComp} />
                </div>
              )}

              {/* Group Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {groupComp.groups.map(group => (
                  <div key={group} className="border border-gray-200 dark:border-gray-700 rounded-lg p-4 hover:shadow-md transition-shadow">
                    <p className="text-sm font-semibold text-gray-900 dark:text-white mb-4">
                      {group}
                    </p>

                    <div className="space-y-3">
                      {/* Before */}
                      <div>
                        <div className="flex justify-between mb-1">
                          <span className="text-xs text-gray-600 dark:text-gray-400">Before Mitigation</span>
                          <span className="text-sm font-bold text-red-600 dark:text-red-400">
                            {groupComp.before[group]?.toFixed(1) || 'N/A'}%
                          </span>
                        </div>
                        <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-1.5">
                          <div
                            className="bg-red-500 h-1.5 rounded-full"
                            style={{ width: `${Math.max(0, Math.min(100, groupComp.before[group] || 0))}%` }}
                          />
                        </div>
                      </div>

                      {/* After */}
                      <div>
                        <div className="flex justify-between mb-1">
                          <span className="text-xs text-gray-600 dark:text-gray-400">After Mitigation</span>
                          <span className="text-sm font-bold text-green-600 dark:text-green-400">
                            {groupComp.after[group]?.toFixed(1) || 'N/A'}%
                          </span>
                        </div>
                        <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-1.5">
                          <div
                            className="bg-green-500 h-1.5 rounded-full"
                            style={{ width: `${Math.max(0, Math.min(100, groupComp.after[group] || 0))}%` }}
                          />
                        </div>
                      </div>

                      {/* Improvement */}
                      <div className={`pt-2 border-t border-gray-200 dark:border-gray-600 ${
                        groupComp.improvement[group] >= 0
                          ? 'text-green-600 dark:text-green-400'
                          : 'text-red-600 dark:text-red-400'
                      }`}>
                        <p className="text-xs font-semibold">Improvement:</p>
                        <p className="text-lg font-bold">
                          {groupComp.improvement[group] >= 0 ? '+' : ''}
                          {groupComp.improvement[group]?.toFixed(1) || 'N/A'}%
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Summary Box */}
      <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-lg p-6">
        <h4 className="font-semibold text-gray-900 dark:text-white mb-2">
          Summary
        </h4>
        <p className="text-sm text-gray-700 dark:text-gray-300">
          The <strong>{strategyName}</strong> strategy achieves a fairness improvement of{' '}
          <strong>+{comparisonData.fairnessMetrics?.overallScoreAfter - comparisonData.fairnessMetrics?.overallScoreBefore}%</strong> while maintaining model performance. 
          Group disparities are reduced significantly, particularly for historically disadvantaged groups.
        </p>
      </div>
    </div>
  );
};

export default BeforeAfterComparison;