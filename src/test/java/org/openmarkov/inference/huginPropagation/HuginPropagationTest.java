/*
* Copyright 2011 CISIAD, UNED, Spain
*
* Licensed under the European Union Public Licence, version 1.1 (EUPL)
*
* Unless required by applicable law, this code is distributed
* on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
*/

package org.openmarkov.inference.huginPropagation;

import static org.junit.Assert.assertEquals;

import java.lang.management.ManagementFactory;
import java.lang.management.ThreadMXBean;
import java.util.ArrayList;
import java.util.HashMap;

import org.junit.Before;
import org.junit.Test;
import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.InferenceAlgorithmTests;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.network.EvidenceCase;
import org.openmarkov.core.model.network.Finding;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.inference.huginPropagation.ClusterOfVariables;
import org.openmarkov.inference.huginPropagation.ClusterPropagation;
import org.openmarkov.inference.huginPropagation.HuginPropagation;


public class HuginPropagationTest extends InferenceAlgorithmTests {

   
    private final double maxError = 0.0001;
    
    @Before public void setUp() throws Exception {
        //logFile = LogFile.getUniqueInstance();
    	super.setUp();
    }

	@Override
	public InferenceAlgorithm buildInferenceAlgorithm(ProbNet probNet)
			throws NotEvaluableNetworkException {
		HuginPropagation algorithm = null;
		try {
			algorithm = new HuginPropagation(probNet);
		} catch (ConstraintViolationException e) {
			// TODO Auto-generated catch block
			e.printStackTrace();
		}
		return algorithm;
	}
    
 /*   @SuppressWarnings("unchecked")
	@Test
    public void testHugin1() throws Exception {
	   	String bayesNetName;
        ProbNet probNet;
        EvidenceCase evidence;
        EliminationHeuristic heuristic;
        HashMap<Variable, Potential> posteriorProbabilities;
        PNESupport pNESupport;
        ClusterPropagation propagation;
        
        // first test: asia.elv
        // gets a priori probabilities
	   	bayesNetName = IOTests.testsPath + "asia.elv";
        probNet = ElviraParser.getUniqueInstance().loadProbNet(bayesNetName);
        evidence = null;

        heuristic = new CanoMoralElimination(
        		probNet,
        		(ArrayList<Variable>)probNet.getChanceAndDecisionVariables()
        			.clone()); 
	   	
        posteriorProbabilities = null;
        pNESupport = new PNESupport(probNet, false);
        propagation = 
            new HuginPropagation(probNet, heuristic, pNESupport);
        ((HuginPropagation)propagation).setStorageLevel(0);
        propagation.compilePriorPotentials();
	   	
        posteriorProbabilities = propagation
        	.individualProbabilities(evidence);
        
        // test probabilities
        Variable A = probNet.getVariable("A");
        TablePotential tpA = (TablePotential)posteriorProbabilities.get(A);
        assertEquals(tpA.values[0], 0.9900, maxError);
        assertEquals(tpA.values[1], 0.0100, maxError);

        Variable S = probNet.getVariable("S");
        TablePotential tpS = (TablePotential)posteriorProbabilities.get(S);
        assertEquals(tpS.values[0], 0.5, maxError);
        assertEquals(tpS.values[1], 0.5, maxError);

        Variable T = probNet.getVariable("T");
        TablePotential tpT = (TablePotential)posteriorProbabilities.get(T);
        assertEquals(tpT.values[0], 0.9896, maxError);
        assertEquals(tpT.values[1], 0.0104, maxError);

        Variable L = probNet.getVariable("L");
        TablePotential tpL = (TablePotential)posteriorProbabilities.get(L);
        assertEquals(tpL.values[0], 0.945, maxError);
        assertEquals(tpL.values[1], 0.055, maxError);

        Variable B = probNet.getVariable("B");
        TablePotential tpB = (TablePotential)posteriorProbabilities.get(B);
        assertEquals(tpB.values[0], 0.55, maxError);
        assertEquals(tpB.values[1], 0.45, maxError);

        Variable E = probNet.getVariable("E");
        TablePotential tpE = (TablePotential)posteriorProbabilities.get(E);
        assertEquals(tpE.values[0], 0.935172, maxError);
        assertEquals(tpE.values[1], 0.064828, maxError);

        Variable X = probNet.getVariable("X");
        TablePotential tpX = (TablePotential)posteriorProbabilities.get(X);
        assertEquals(tpX.values[0], 0.8897096, maxError);
        assertEquals(tpX.values[1], 0.1102904, maxError);

        Variable D = probNet.getVariable("D");
        TablePotential tpD = (TablePotential)posteriorProbabilities.get(D);
        assertEquals(tpD.values[0], 0.5640294, maxError);
        assertEquals(tpD.values[1], 0.4359706, maxError);
    }*/

 /*   @SuppressWarnings("unchecked")
	@Test
	public void testHugin2() throws Exception {
    	String bayesNetName;
    	ProbNet probNet;
    	EvidenceCase evidence;
    	EliminationHeuristic heuristic;
    	HashMap<Variable, Potential> posteriorProbabilities;
    	PNESupport pNESupport;
    	ClusterPropagation propagation;
    	
    	bayesNetName = IOTests.testsPath + "PruebaInferencia.elv";
    	logFile.setVerbosity(1);
    	//      String name = new String();

    	// Initialize test variables
    	ClusterOfVariables.collectEvidenceInvocations = 0;
    	ClusterOfVariables.distributeEvidenceInvocations = 0;

    	probNet =ElviraParser.getUniqueInstance().loadProbNet(bayesNetName);

		ArrayList<Variable> queryVariables = new ArrayList<Variable>();
		evidence = new EvidenceCase();
		Variable A = probNet.getVariable("A");
		Variable D = probNet.getVariable("D");
		Variable E = probNet.getVariable("E");
		Finding aFinding = new Finding(A, 1);
		Finding dFinding = new Finding(D, 1);
		evidence.addFinding(aFinding);
		evidence.addFinding(dFinding);
		queryVariables.add(E);

		for (int storageLevel = 0; storageLevel < 3; storageLevel++) {
			heuristic = new CanoMoralElimination(
					probNet, 
					(ArrayList<Variable>)
					probNet.getChanceAndDecisionVariables().clone()); 

			logFile.write(6, "");

			pNESupport = new PNESupport(probNet, false);
			propagation = 
				new HuginPropagation(probNet, heuristic, pNESupport);
			((HuginPropagation)propagation).setStorageLevel(storageLevel);
			propagation.compilePriorPotentials();

			posteriorProbabilities = 
				propagation.individualProbabilities(evidence);

			TablePotential ePotential = 
				(TablePotential)posteriorProbabilities.get(E);
			ePotential = DiscretePotentialOperations.normalize(ePotential);
			assertEquals(0.74935933, ePotential.values[1], maxError);
		}
    }*/

  /*  @SuppressWarnings("unchecked")
	@Test
    public void testHugin3() throws Exception {
	   	String bayesNetName;
        ProbNet probNet;
        EvidenceCase evidence;
        EliminationHeuristic heuristic;
        HashMap<Variable, Potential> posteriorProbabilities;
        PNESupport pNESupport;
        ClusterPropagation propagation;
        
	   	bayesNetName = IOTests.testsPath + "alarm.elv";
        for (int storageLevel = 0; storageLevel <= 2; storageLevel++) {
            logFile.setVerbosity(1);
//            String name = new String();
            
            // Initialize test variables
            ClusterOfVariables.collectEvidenceInvocations = 0;
            ClusterOfVariables.distributeEvidenceInvocations = 0;
            
            probNet =ElviraParser.getUniqueInstance().loadProbNet(bayesNetName);

            evidence = null;

            heuristic = new CanoMoralElimination(
                probNet, 
                (ArrayList<Variable>)
                    probNet.getChanceAndDecisionVariables().clone()); 

            logFile.write(6, "");

            // Gets number of times to apply the algorithm
            int n = 1;
            // Initialize a variable to record time
            ThreadMXBean threadMXBean = ManagementFactory.getThreadMXBean();
            if (!threadMXBean.isThreadCpuTimeSupported()) {
                threadMXBean.setThreadCpuTimeEnabled(true);
            }
            long beginTime1, endTime1;
            // Record time before algorithm
            beginTime1 = threadMXBean.getCurrentThreadCpuTime();

            // Use the algorithm 'n' times
            pNESupport = new PNESupport(probNet, false);
            propagation = 
                new HuginPropagation(probNet, heuristic, pNESupport);
            ((HuginPropagation)propagation).setStorageLevel(storageLevel);
            propagation.compilePriorPotentials();

            endTime1 = threadMXBean.getCurrentThreadCpuTime();
            logFile.write(7, "");

            double seconds = new Double(endTime1 - beginTime1)
                    / new Double(1000000000);
            seconds /= n;
            logFile.write(7, "Tiempo de compilaci�n: " + seconds);
            logFile.write(7, "");
            
            posteriorProbabilities = propagation
            	.individualProbabilities(evidence);

            Variable HISTORY = probNet.getVariable("HISTORY");
            TablePotential tpHISTORY = 
            	(TablePotential)posteriorProbabilities.get(HISTORY);
            assertEquals(0.9455, tpHISTORY.values[0], maxError);
            
            Variable LVEDVOLUME = probNet.getVariable("LVEDVOLUME");
            TablePotential tpLVEDVOLUME = 
            	(TablePotential)posteriorProbabilities.get(LVEDVOLUME);
            assertEquals(0.2095, tpLVEDVOLUME.values[0], maxError);
        }
    }*/

}
