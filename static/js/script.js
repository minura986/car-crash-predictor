// static/js/script.js - Complete updated version for Pipeline model
document.addEventListener('DOMContentLoaded', function() {
    console.log('🚀 Car Crash Severity Predictor initialized');
    
    // DOM Elements
    const predictionForm = document.getElementById('predictionForm');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultsSection = document.getElementById('resultsSection');
    const alertContainer = document.getElementById('alertContainer');
    const healthStatus = document.getElementById('healthStatus');
    
    // Store field mapping
    window.fieldMapping = {
        numeric: {},
        categorical: {},
        binary: {}
    };
    
    // Store model info
    window.modelInfo = {
        isPipeline: false,
        targetClasses: []
    };
    
    // Initialize
    loadFeatures();
    checkHealth();
    
    // Load form features from server
    async function loadFeatures() {
        try {
            console.log('📡 Loading form features...');
            showLoading(true, 'Loading form configuration...');
            
            const response = await fetch('/features');
            
            if (!response.ok) {
                throw new Error(`Server error: ${response.status}`);
            }
            
            const data = await response.json();
            console.log('✅ Features response:', data);
            
            if (data.success) {
                // Store model info
                window.modelInfo.isPipeline = data.model_is_pipeline || false;
                window.modelInfo.targetClasses = data.model_info?.target_classes || ['Fatal', 'Minor Injury', 'Severe Injury'];
                
                console.log(`🤖 Model type: ${window.modelInfo.isPipeline ? 'Pipeline' : 'Classifier'}`);
                console.log(`🎯 Target classes: ${window.modelInfo.targetClasses}`);
                
                // Store field mapping
                window.fieldMapping = {
                    numeric: {},
                    categorical: {},
                    binary: {}
                };
                
                // Map simple names to display names
                data.features.numeric.simple.forEach((simple, idx) => {
                    window.fieldMapping.numeric[simple] = data.features.numeric.display[idx];
                });
                data.features.categorical.simple.forEach((simple, idx) => {
                    window.fieldMapping.categorical[simple] = data.features.categorical.display[idx];
                });
                data.features.binary.simple.forEach((simple, idx) => {
                    window.fieldMapping.binary[simple] = data.features.binary.display[idx];
                });
                
                // Render the form
                renderFormFields(data.features);
                showLoading(false);
                console.log('✅ Form loaded successfully');
            } else {
                throw new Error(data.error || 'Failed to load features');
            }
        } catch (error) {
            console.error('❌ Error loading features:', error);
            showLoading(false);
            showAlert(`Could not load form: ${error.message}`, 'danger');
        }
    }
    
    // Render all form fields
    function renderFormFields(features) {
        // Clear window.fieldMapping
        window.fieldMapping = { numeric: {}, categorical: {}, binary: {} };
        
        // Render each section
        renderFieldSection('numericFields', features.numeric, 'number');
        renderFieldSection('categoricalFields', features.categorical, 'select');
        renderFieldSection('binaryFields', features.binary, 'binary');
        
        console.log(`📊 Field mapping created`);
        console.log(`📋 Total fields: ${features.numeric.simple.length + features.categorical.simple.length + features.binary.simple.length}`);
    }
    
    // Render a section of form fields
    function renderFieldSection(containerId, featureData, fieldType) {
        const container = document.getElementById(containerId);
        if (!container) {
            console.error(`❌ Container not found: ${containerId}`);
            return;
        }
        
        container.innerHTML = '';
        
        featureData.simple.forEach((simpleName, index) => {
            const displayName = featureData.display[index];
            const fieldId = simpleName;
            
            // Store mapping
            if (fieldType === 'number') {
                window.fieldMapping.numeric[fieldId] = displayName;
            } else if (fieldType === 'select') {
                window.fieldMapping.categorical[fieldId] = displayName;
            } else if (fieldType === 'binary') {
                window.fieldMapping.binary[fieldId] = displayName;
            }
            
            const div = document.createElement('div');
            div.className = 'mb-3';
            
            if (fieldType === 'number') {
                // Numeric field
                const { defaultValue, placeholder, step, min, max } = getNumericFieldConfig(displayName);
                
                div.innerHTML = `
                    <label for="${fieldId}" class="form-label">
                        <i class="fas fa-chart-line"></i> ${displayName}
                    </label>
                    <input type="number" 
                           class="form-control" 
                           id="${fieldId}" 
                           name="${fieldId}" 
                           step="${step}" 
                           min="${min}"
                           ${max ? `max="${max}"` : ''}
                           value="${defaultValue}"
                           placeholder="${placeholder}"
                           required>
                    <div class="form-text">${placeholder}</div>
                `;
            } else {
                // Select field (categorical or binary)
                const options = getOptionsForField(displayName, fieldType);
                const defaultValue = getDefaultForField(displayName, fieldType);
                
                // Find default option index
                let defaultIndex = options.indexOf(defaultValue);
                if (defaultIndex === -1) defaultIndex = 0;
                
                div.innerHTML = `
                    <label for="${fieldId}" class="form-label">
                        <i class="fas fa-${fieldType === 'binary' ? 'toggle-on' : 'list'}"></i> ${displayName}
                    </label>
                    <select class="form-select" id="${fieldId}" name="${fieldId}" required>
                        ${options.map((opt, idx) => 
                            `<option value="${opt}" ${idx === defaultIndex ? 'selected' : ''}>${opt}</option>`
                        ).join('')}
                    </select>
                `;
            }
            
            container.appendChild(div);
        });
    }
    
    // Helper functions for field configuration
    function getNumericFieldConfig(displayName) {
        const lower = displayName.toLowerCase();
        
        if (lower.includes('speed')) {
            return { 
                defaultValue: 60, 
                placeholder: 'Enter speed in km/h (0-200)', 
                step: '1', 
                min: '0',
                max: '200'
            };
        } else if (lower.includes('age')) {
            if (lower.includes('driver')) {
                return { 
                    defaultValue: 35, 
                    placeholder: 'Driver age in years (18-100)', 
                    step: '1', 
                    min: '18',
                    max: '100'
                };
            } else if (lower.includes('vehicle')) {
                return { 
                    defaultValue: 8, 
                    placeholder: 'Vehicle age in years (0-50)', 
                    step: '1', 
                    min: '0',
                    max: '50'
                };
            }
            return { 
                defaultValue: 30, 
                placeholder: 'Age in years', 
                step: '1', 
                min: '0' 
            };
        } else if (lower.includes('angle')) {
            return { 
                defaultValue: 90, 
                placeholder: 'Impact angle (0-180 degrees)', 
                step: '1', 
                min: '0', 
                max: '180' 
            };
        } else if (lower.includes('experience')) {
            return { 
                defaultValue: 10, 
                placeholder: 'Years of driving experience (0-60)', 
                step: '1', 
                min: '0',
                max: '60'
            };
        } else if (lower.includes('distance') || lower.includes('visibility')) {
            return { 
                defaultValue: 100, 
                placeholder: 'Distance in meters (0-1000)', 
                step: '1', 
                min: '0',
                max: '1000'
            };
        } else if (lower.includes('bac') || lower.includes('alcohol')) {
            return { 
                defaultValue: 0.0, 
                placeholder: 'Blood alcohol content (0.0-0.15)', 
                step: '0.01', 
                min: '0', 
                max: '0.15' 
            };
        }
        
        return { 
            defaultValue: 0, 
            placeholder: 'Enter value', 
            step: '0.1', 
            min: '0' 
        };
    }
    
    function getOptionsForField(displayName, fieldType) {
        const lower = displayName.toLowerCase();
        
        // CRITICAL: These categories MUST match exactly what was used in training
        
        if (fieldType === 'binary') {
            if (lower.includes('airbag') || lower.includes('seatbelt')) {
                // For Pipeline, these must be EXACT strings
                return ['Yes', 'No'];
            } else if (lower.includes('brake') || lower.includes('tire')) {
                // For Pipeline, these must be EXACT strings
                return ['Good', 'Worn Out'];
            }
        }
        
        // Categorical fields - MUST MATCH TRAINING CATEGORIES EXACTLY
        if (lower.includes('weather')) {
            // Based on the warnings from your test, these are likely the categories
            return ['Clear', 'Rainy', 'Snowy', 'Foggy'];
        } else if (lower.includes('road')) {
            return ['Dry', 'Wet', 'Icy'];
        } else if (lower.includes('crash type')) {
            // Warning showed column 2 - this might be Crash Type
            return ['Frontal', 'Side', 'Rear', 'Rollover'];
        } else if (lower.includes('vehicle type')) {
            // Warning showed column 4 - this might be Vehicle Type
            return ['Sedan', 'SUV', 'Truck', 'Motorcycle'];
        } else if (lower.includes('distraction')) {
            return ['None', 'Low', 'Medium', 'High'];
        } else if (lower.includes('time of day') || lower.includes('time')) {
            return ['Day', 'Night', 'Dawn/Dusk'];
        } else if (lower.includes('traffic') || lower.includes('density')) {
            return ['Low', 'Medium', 'High'];
        }
        
        // Default fallback
        return ['Option 1', 'Option 2', 'Option 3'];
    }
    
    function getDefaultForField(displayName, fieldType) {
        const lower = displayName.toLowerCase();
        
        if (fieldType === 'binary') {
            if (lower.includes('airbag') || lower.includes('seatbelt')) {
                return 'Yes';
            } else if (lower.includes('brake') || lower.includes('tire')) {
                return 'Good';
            }
        }
        
        // Categorical defaults
        if (lower.includes('weather')) {
            return 'Clear';
        } else if (lower.includes('road')) {
            return 'Dry';
        } else if (lower.includes('crash type')) {
            return 'Frontal';
        } else if (lower.includes('vehicle type')) {
            return 'Sedan';
        } else if (lower.includes('distraction')) {
            return 'None';
        } else if (lower.includes('time of day') || lower.includes('time')) {
            return 'Day';
        } else if (lower.includes('traffic') || lower.includes('density')) {
            return 'Medium';
        }
        
        return ''; // No default
    }
    
    // Handle form submission
    predictionForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        console.log('📝 Form submitted');
        
        // Hide previous results and alerts
        resultsSection.classList.add('d-none');
        clearAlerts();
        
        // Show loading spinner
        showLoading(true, 'Processing your prediction...');
        
        // Collect form data
        const data = {};
        let isValid = true;
        let validationErrors = [];
        
        const formElements = predictionForm.elements;
        for (let element of formElements) {
            if (element.name && element.type !== 'submit' && element.type !== 'reset') {
                let value;
                
                if (element.type === 'number') {
                    value = element.value ? parseFloat(element.value) : 0;
                    if (isNaN(value)) {
                        element.classList.add('is-invalid');
                        isValid = false;
                        validationErrors.push(`${element.name} must be a valid number`);
                    } else {
                        // Check min/max bounds
                        const min = parseFloat(element.min) || -Infinity;
                        const max = parseFloat(element.max) || Infinity;
                        if (value < min || value > max) {
                            element.classList.add('is-invalid');
                            isValid = false;
                            validationErrors.push(`${element.name} must be between ${min} and ${max}`);
                        } else {
                            element.classList.remove('is-invalid');
                            element.classList.add('is-valid');
                        }
                    }
                } else if (element.type === 'select-one') {
                    value = element.value;
                    if (!value) {
                        element.classList.add('is-invalid');
                        isValid = false;
                        validationErrors.push(`${element.name} is required`);
                    } else {
                        element.classList.remove('is-invalid');
                        element.classList.add('is-valid');
                    }
                } else {
                    value = element.value;
                }
                
                if (value !== undefined && value !== '') {
                    data[element.name] = value;
                }
            }
        }
        
        console.log('📤 Form data collected:', data);
        
        if (!isValid) {
            showLoading(false);
            showAlert(`Please fix the following errors:<br>• ${validationErrors.join('<br>• ')}`, 'danger');
            return;
        }
        
        if (Object.keys(data).length === 0) {
            showLoading(false);
            showAlert('No data entered. Please fill in the form.', 'warning');
            return;
        }
        
        // Log what we're sending for debugging
        console.log('🔍 Data being sent to server:');
        Object.keys(data).forEach(key => {
            console.log(`  ${key}: ${data[key]} (${typeof data[key]})`);
        });
        
        try {
            console.log('📨 Sending prediction request...');
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            console.log('📥 Received response:', result);
            
            // Hide loading spinner
            showLoading(false);
            
            if (result.success) {
                displayResults(result, data);
                resultsSection.classList.remove('d-none');
                
                // Smooth scroll to results
                setTimeout(() => {
                    resultsSection.scrollIntoView({ 
                        behavior: 'smooth', 
                        block: 'start' 
                    });
                }, 100);
            } else {
                showAlert(`Prediction failed: ${result.error}`, 'danger');
            }
            
        } catch (error) {
            console.error('❌ Network error:', error);
            showLoading(false);
            showAlert(`Network error: ${error.message}. Please check your connection.`, 'danger');
        }
    });
    
    // Display prediction results
    function displayResults(result, inputData) {
        const resultDiv = document.getElementById('predictionResult');
        const inputParamsTable = document.getElementById('inputParamsTable');
        const recommendationsDiv = document.getElementById('recommendations');
        
        if (!resultDiv) {
            console.error('❌ Result div not found');
            return;
        }
        
        // Display prediction with risk level
        const riskClass = `risk-${result.risk_level}`;
        const riskLabels = {
            high: '⚠️ HIGH RISK',
            moderate: '🟠 MODERATE RISK',
            low: '🟢 LOW RISK',
            info: 'ℹ️ INFORMATION'
        };
        
        const riskDescriptions = {
            high: 'Fatal injury likely. Immediate emergency response required.',
            moderate: 'Severe injury possible. Urgent medical attention needed.',
            low: 'Minor injury expected. Medical evaluation recommended.',
            info: 'No significant injury expected. Safety check advised.'
        };
        
        // Show probabilities if available
        let probabilityHtml = '';
        if (result.probabilities) {
            probabilityHtml = `
                <div class="mt-3">
                    <h6><i class="fas fa-chart-pie"></i> Prediction Probabilities:</h6>
                    <div class="progress" style="height: 25px;">
                        ${Object.entries(result.probabilities).map(([className, prob]) => {
                            let bgClass = 'bg-secondary';
                            if (className === 'Fatal') bgClass = 'bg-danger';
                            else if (className === 'Severe Injury') bgClass = 'bg-warning';
                            else if (className === 'Minor Injury') bgClass = 'bg-success';
                            
                            return `
                                <div class="progress-bar ${bgClass}" 
                                     style="width: ${prob * 100}%"
                                     title="${className}: ${(prob * 100).toFixed(1)}%">
                                    ${className === result.prediction ? `<strong>${(prob * 100).toFixed(0)}%</strong>` : ''}
                                </div>
                            `;
                        }).join('')}
                    </div>
                    <div class="d-flex justify-content-between mt-1 small">
                        ${Object.entries(result.probabilities).map(([className, prob]) => `
                            <span>${className}: ${(prob * 100).toFixed(1)}%</span>
                        `).join('')}
                    </div>
                </div>
            `;
        }
        
        resultDiv.innerHTML = `
            <div class="row align-items-center">
                <div class="col-md-6">
                    <div class="${riskClass} risk-badge p-4 text-center">
                        <h2 class="mb-3">${riskLabels[result.risk_level] || 'UNKNOWN RISK'}</h2>
                        <h3 class="mb-0">${result.prediction}</h3>
                        <p class="mt-3 mb-0">
                            <i class="fas fa-chart-line"></i> 
                            Confidence: ${(result.confidence * 100).toFixed(1)}%
                        </p>
                        ${probabilityHtml}
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="p-4">
                        <h4><i class="fas fa-info-circle"></i> Assessment</h4>
                        <p class="lead">${riskDescriptions[result.risk_level] || 'Risk assessment completed.'}</p>
                        <div class="mt-4">
                            <h5><i class="fas fa-clock"></i> Recommended Response Time</h5>
                            <div class="progress" style="height: 20px;">
                                <div class="progress-bar ${result.risk_level === 'high' ? 'bg-danger' : result.risk_level === 'moderate' ? 'bg-warning' : 'bg-success'}" 
                                     style="width: ${result.risk_level === 'high' ? '100' : result.risk_level === 'moderate' ? '75' : '30'}%">
                                    ${result.risk_level === 'high' ? 'IMMEDIATE' : result.risk_level === 'moderate' ? 'WITHIN 30 MINUTES' : 'WHEN CONVENIENT'}
                                </div>
                            </div>
                            <p class="small text-muted mt-2">
                                <i class="fas fa-lightbulb"></i>
                                Response time: ${result.response_time}s | 
                                Model: ${result.model_type || 'Unknown'}
                            </p>
                        </div>
                    </div>
                </div>
            </div>
        `;
        
        // Display input parameters in table
        if (inputParamsTable && inputParamsTable.tBodies[0]) {
            const tbody = inputParamsTable.tBodies[0];
            tbody.innerHTML = '';
            
            Object.keys(inputData).forEach(key => {
                // Get display name from mapping
                let displayName = key;
                if (window.fieldMapping.numeric && window.fieldMapping.numeric[key]) {
                    displayName = window.fieldMapping.numeric[key];
                } else if (window.fieldMapping.categorical && window.fieldMapping.categorical[key]) {
                    displayName = window.fieldMapping.categorical[key];
                } else if (window.fieldMapping.binary && window.fieldMapping.binary[key]) {
                    displayName = window.fieldMapping.binary[key];
                }
                
                const row = tbody.insertRow();
                const cell1 = row.insertCell(0);
                const cell2 = row.insertCell(1);
                
                cell1.innerHTML = `<strong>${displayName}</strong>`;
                
                // Format value based on type
                let value = inputData[key];
                let badgeClass = 'bg-primary';
                
                // Color code based on risk
                if (displayName.toLowerCase().includes('speed') && value > 100) {
                    badgeClass = 'bg-danger';
                } else if (displayName.toLowerCase().includes('alcohol') && value > 0.05) {
                    badgeClass = 'bg-warning';
                } else if ((displayName.toLowerCase().includes('airbag') || displayName.toLowerCase().includes('seatbelt')) && value === 'No') {
                    badgeClass = 'bg-warning';
                }
                
                cell2.innerHTML = `<span class="badge ${badgeClass}">${value}</span>`;
            });
        }
        
        // Display recommendations
        if (recommendationsDiv) {
            const recommendations = {
                high: [
                    '🚑 <strong>Call emergency services immediately (911/112)</strong>',
                    '⚠️ <strong>Do not move injured persons</strong> unless in immediate danger',
                    '🆘 <strong>Apply pressure</strong> to stop any bleeding',
                    '📞 <strong>Notify</strong> family/emergency contacts',
                    '🏥 <strong>Prepare for ambulance arrival</strong> by clearing access'
                ],
                moderate: [
                    '🏥 <strong>Seek medical evaluation within 30 minutes</strong>',
                    '📋 <strong>Document all injuries</strong> and symptoms',
                    '🚗 <strong>Arrange transportation</strong> to nearest medical facility',
                    '💊 <strong>Administer basic first aid</strong> as needed',
                    '📸 <strong>Take photos</strong> of the scene and injuries'
                ],
                low: [
                    '🩹 <strong>Apply basic first aid</strong> for minor injuries',
                    '👁️ <strong>Monitor for delayed symptoms</strong> (next 24 hours)',
                    '📝 <strong>File accident report</strong> if required',
                    '🚗 <strong>Check vehicle for damage</strong>',
                    '💊 <strong>Consider over-the-counter pain relief</strong> if needed'
                ],
                info: [
                    '✅ <strong>Perform safety check</strong> of all occupants',
                    '📸 <strong>Document the scene</strong> for insurance purposes',
                    '🔍 <strong>Check vehicle</strong> for any hidden damage',
                    '📋 <strong>File necessary reports</strong> with authorities if needed',
                    '🚗 <strong>Drive safely</strong> to your destination'
                ]
            };
            
            const recList = recommendations[result.risk_level] || recommendations.info;
            recommendationsDiv.innerHTML = `
                <div class="alert alert-${result.risk_level === 'high' ? 'danger' : result.risk_level === 'moderate' ? 'warning' : 'success'}">
                    <h6><i class="fas fa-list-check"></i> Recommended Actions:</h6>
                    <ul class="mb-0">
                        ${recList.map(item => `<li>${item}</li>`).join('')}
                    </ul>
                </div>
            `;
        }
    }
    
    // Health check
    async function checkHealth() {
        try {
            const response = await fetch('/health');
            const data = await response.json();
            
            if (healthStatus) {
                if (data.status === 'healthy') {
                    healthStatus.className = 'badge bg-success';
                    healthStatus.textContent = 'Healthy ✓';
                    
                    // Add model type to status
                    if (data.model_type) {
                        healthStatus.title = `Model type: ${data.model_type}`;
                    }
                } else {
                    healthStatus.className = 'badge bg-danger';
                    healthStatus.textContent = 'Unhealthy ✗';
                }
            }
        } catch (error) {
            console.error('Health check failed:', error);
            if (healthStatus) {
                healthStatus.className = 'badge bg-warning';
                healthStatus.textContent = 'Unreachable ⚠';
            }
        }
    }
    
    // Loading spinner
    function showLoading(show, message = '') {
        if (!loadingSpinner) return;
        
        if (show) {
            loadingSpinner.classList.remove('d-none');
            loadingSpinner.style.display = 'flex';
            
            // Update message if provided
            const messageElement = loadingSpinner.querySelector('h3');
            if (messageElement && message) {
                messageElement.textContent = message;
            }
            
            // Disable form while loading
            if (predictionForm) {
                const formElements = predictionForm.querySelectorAll('input, select, button');
                formElements.forEach(element => {
                    element.disabled = true;
                    element.style.opacity = '0.7';
                    element.style.cursor = 'not-allowed';
                });
            }
        } else {
            loadingSpinner.classList.add('d-none');
            loadingSpinner.style.display = 'none';
            
            // Re-enable form
            if (predictionForm) {
                const formElements = predictionForm.querySelectorAll('input, select, button');
                formElements.forEach(element => {
                    element.disabled = false;
                    element.style.opacity = '1';
                    element.style.cursor = '';
                });
            }
        }
    }
    
    // Alert functions
    function showAlert(message, type = 'info') {
        if (!alertContainer) return;
        
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
        alertDiv.setAttribute('role', 'alert');
        alertDiv.innerHTML = `
            <div class="d-flex align-items-center">
                <i class="fas fa-${getAlertIcon(type)} me-2"></i>
                <div>${message}</div>
            </div>
            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
        `;
        alertContainer.appendChild(alertDiv);
        
        // Auto-dismiss after 5 seconds for non-danger alerts
        if (type !== 'danger') {
            setTimeout(() => {
                if (alertDiv.parentNode) {
                    alertDiv.remove();
                }
            }, 5000);
        }
    }
    
    function getAlertIcon(type) {
        const icons = {
            danger: 'exclamation-triangle',
            warning: 'exclamation-circle',
            success: 'check-circle',
            info: 'info-circle'
        };
        return icons[type] || 'info-circle';
    }
    
    function clearAlerts() {
        if (alertContainer) {
            alertContainer.innerHTML = '';
        }
    }
    
    // Form reset handler
    predictionForm.addEventListener('reset', function() {
        resultsSection.classList.add('d-none');
        clearAlerts();
        showLoading(false);
        
        // Clear validation classes
        const formElements = predictionForm.querySelectorAll('input, select');
        formElements.forEach(element => {
            element.classList.remove('is-valid', 'is-invalid');
        });
    });
    
    // Real-time validation for numeric fields
    document.addEventListener('input', function(e) {
        if (e.target.type === 'number') {
            const value = parseFloat(e.target.value);
            const min = parseFloat(e.target.min) || -Infinity;
            const max = parseFloat(e.target.max) || Infinity;
            
            if (isNaN(value) || value < min || value > max) {
                e.target.classList.add('is-invalid');
                e.target.classList.remove('is-valid');
            } else {
                e.target.classList.remove('is-invalid');
                e.target.classList.add('is-valid');
            }
        }
    });
    
    // Refresh health status every minute
    setInterval(checkHealth, 60000);
    
    // Add keyboard shortcuts
    document.addEventListener('keydown', function(e) {
        // Ctrl+Enter to submit form
        if (e.ctrlKey && e.key === 'Enter') {
            e.preventDefault();
            predictionForm.dispatchEvent(new Event('submit'));
        }
        
        // Esc to reset form
        if (e.key === 'Escape') {
            predictionForm.reset();
        }
    });
    
    // Initialize tooltips
    if (typeof bootstrap !== 'undefined') {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function(tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }
    
    // Debug: Log all form elements after loading
    setTimeout(() => {
        if (predictionForm) {
            console.log('🔍 Form elements loaded:');
            const totalElements = predictionForm.elements.length;
            let validElements = 0;
            
            for (let element of predictionForm.elements) {
                if (element.name && element.type !== 'submit' && element.type !== 'reset') {
                    validElements++;
                }
            }
            
            console.log(`  Total elements: ${totalElements}`);
            console.log(`  Input elements: ${validElements}`);
            
            // Show model info
            console.log(`🤖 Model info:`, window.modelInfo);
        }
    }, 1500);
});