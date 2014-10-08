/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.exception.UnexpectedInferenceException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.InvalidStateException;
import org.openmarkov.core.exception.WrongGraphStructureException;
import org.openmarkov.core.exception.NodeNotFoundException;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.PartialOrder;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.inference.heuristic.HeuristicFactory;
import org.openmarkov.core.model.graph.Link;
import org.openmarkov.core.model.network.*;
import org.openmarkov.core.model.network.constraint.OnlyDirectedLinks;
import org.openmarkov.core.model.network.constraint.OnlyUndirectedLinks;
import org.openmarkov.core.model.network.potential.EvidencePotentials;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.type.BayesianNetworkType;
import org.openmarkov.core.model.network.type.InfluenceDiagramType;
import org.openmarkov.core.model.network.type.MarkovNetworkType;
import org.openmarkov.inference.heuristic.minimalFillIn.MinimalFillIn;
import org.openmarkov.inference.heuristic.minimalCliqueSize.minimalCliqueSize;

// import es.uned.cisiad.artaso.tfm.algorithmsComparison.tools.ACProfiling;

import java.util.HashMap;
import java.util.List;
import java.util.ArrayList;
import java.util.Stack;
import java.util.Collections;
import java.util.Arrays;
import java.util.Iterator;


/**
 * This abstract class defines the basic operations to create a
 * <code>ClusterForest</code> given a <code>ProbNet</code> and to obtain the
 * individual and join probabilities of a set of variables.
 * @author marias
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0
 */
public abstract class ClusterPropagation extends InferenceAlgorithm
{

    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm
     */
    public enum StorageLevel {
        NO_STORAGE, // No storage
        MEDIUM, // Medium storage = up going messages
        FULL // Maximum storage = up going messages and posterior potentials.
    }

    // Attributes
    protected ClusterForest        clusterForest;
    /** Indicates next node to eliminate when compiling the net. */
    protected EliminationHeuristic heuristic;
    protected boolean              netCompiled;
    protected boolean              isEvidencePropagated;
    protected boolean              algorithmRefinementLIMID;
    protected EvidenceCase         evidence = new EvidenceCase ();

    /// @@@ Profiling - artasom master thesis
    // ACProfiling acProfiling;

    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm 
     */
    protected StorageLevel storageLevel = StorageLevel.MEDIUM;

    protected String networkType;

    // Variable to store the decisions of the original netowrk in order (necessary for LIMIDs)
    protected List<Variable> probNetDecisionsOrdered;

    public HashMap<Variable, String> getStrategy() {
        return clusterForest.getStrategy();
    }

    @Override
    public TablePotential getGlobalUtility() throws IncompatibleEvidenceException,
            UnexpectedInferenceException {
        // acProfiling.startProfiling();
        getProbsAndUtilities();
        // acProfiling.stopProfiling();
        return clusterForest.getGlobalUtility();
    }

    public void setLIMIDAlgorithmRefinement(boolean algorithmRefinement) {
        this.algorithmRefinementLIMID = algorithmRefinement;
    }

    // Constructor
    /**
     * @param probNet <code>ProbNet</code>.
     * @throws NotEvaluableNetworkException
     */
    public ClusterPropagation (ProbNet probNet, String networkType)
            throws NotEvaluableNetworkException
    {
        super (probNet);
        this.probNet = probNet.copy ();

        PNESupport pNESupport = probNet.getPNESupport ();
        if (pNESupport == null)
        {
            pNESupport = new PNESupport (false);
        }

        this.pNESupport = pNESupport;
        netCompiled = false;
        isEvidencePropagated = false;

        setConditioningVariables(new ArrayList<Variable>());

        this.networkType = networkType;

        probNetDecisionsOrdered = new ArrayList<>(ProbNetOperations.sortTopologically(probNet, probNet.getVariables(NodeType.DECISION)));

        switch (this.networkType) {
            case "BayesianNetwork":
            case "InfluenceDiagram":
                // @@@ Profiling - artasom master thesis
                // acProfiling = new ACProfiling("StrongJunctionTree",this.probNet.getName());
                // Heuristic factory
                setHeuristicFactory(new HeuristicFactory() {
                    @Override
                    public EliminationHeuristic getHeuristic(ProbNet probNet, List<List<Variable>> variables) {
                        return new MinimalFillIn(probNet, variables);
                    }
                });
                break;
            case "LIMID":
                // The reduced soluble LIMID is calculated here because otherwise
                // the order of the decisions would be wrong
                this.probNet = reduceSolubleLIMID(this.probNet);
                // @@@ Profiling - artasom master thesis
                // acProfiling = new ACProfiling("LIMIDversionID",this.probNet.getName());
                // Heuristic factory
                setHeuristicFactory(new HeuristicFactory() {
                    @Override
                    public EliminationHeuristic getHeuristic(ProbNet probNet, List<List<Variable>> variables) {
                        return new minimalCliqueSize(probNet, variables);
                    }
                });
                break;
        }

    }

    // Methods
    /**
     * Creates a ClusterForest given a MarkovNetwork and a query (a set of
     * variables of interest).
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws DoEditException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   List<Node> queryNodes,
                                                   ArrayList<Variable> decisionVariables,
                                                   String networkType)
            throws ConstraintViolationException,
            CanNotDoEditException,
            NonProjectablePotentialException,
            WrongCriterionException,
            DoEditException;

    /**
     * Creates a <code>ClusterForest</code> given a <code>MarkovNet</code>.
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   ArrayList<Variable> decisionVariables,
                                                   String networkType)
            throws DoEditException,
            NonProjectablePotentialException,
            WrongCriterionException;

    @Override
    public boolean isEvaluable (ProbNet probNet)
    {
        return (probNet.getNetworkType ().equals (BayesianNetworkType.getUniqueInstance ()) ||
                probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ()));
    }

    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities ()
            throws IncompatibleEvidenceException
    {
        return getProbsAndUtilities (probNet.getVariables ());
    }


    /**
     * Creates a <code>ClusterForest</code>, introduce the evidence and for each
     * root cluster collects the evidence and distribute the evidence.
     * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables #collectEvidence(int)
     * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables #distributeEvidence(int)
     * @param variablesOfInterest Variables of interst, if any
     * @return A <code>HashMap</code> with a potential for each variable
     *         identified by the variable name
     */
    // * @param evidence
    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities (List<Variable> variablesOfInterest)
            throws IncompatibleEvidenceException
    {
        // to be returned
        HashMap<Variable, TablePotential> individualProbabilities = new HashMap<> ();

        if (!netCompiled)
        {
            compilePriorPotentials ();
        }

        if(!isEvidencePropagated)
        {
            propagateProbabilities();
        }

        if (networkType.compareTo("BayesianNetwork") == 0) {
            // gets the posterior probability of each variable
            List<Variable> variablesNoEvidence = new ArrayList<>(variablesOfInterest);

            // artasom
            List<Variable> variablesOfInterestNoDecisionNoUtility = new ArrayList<>(variablesOfInterest);
            variablesOfInterestNoDecisionNoUtility.removeAll(probNet.getVariables(NodeType.DECISION));
            variablesOfInterestNoDecisionNoUtility.removeAll(probNet.getVariables(NodeType.UTILITY));
            variablesNoEvidence.removeAll(probNet.getVariables(NodeType.DECISION));
            variablesNoEvidence.removeAll(probNet.getVariables(NodeType.UTILITY));
            // artasom

            variablesNoEvidence.removeAll(evidence.getVariables());
            //for (Variable variable : variablesOfInterest)
            for (Variable variable : variablesOfInterestNoDecisionNoUtility) {
                ClusterOfVariables cluster = clusterForest.getCluster(variable);
                List<Variable> variablesToKeep = new ArrayList<>(1);
                variablesToKeep.add(variable);

                // TODO: check if this is this is necessary for SJT
 /*
            individualProbabilities.put (variable,
                                         (TablePotential) DiscretePotentialOperations.marginalize (cluster.getPosteriorPotential (storageLevel),
                                                                                                   variablesToKeep));*/
                individualProbabilities.put(variable,
                        DiscretePotentialOperations.marginalize(cluster.getPosteriorPotential(storageLevel, networkType).get(0),
                                variablesToKeep));

            }
            // Normalize potentials in individualProbabilities
            for (Variable variable : variablesNoEvidence) {
                try {
                    individualProbabilities.put(variable, DiscretePotentialOperations.normalize(individualProbabilities.get(variable)));
                } catch (NormalizeNullVectorException e) {
                    throw new IncompatibleEvidenceException("Incompatible evidence");
                }
            }
            return EvidencePotentials.addEvidencePotentials(individualProbabilities,
                    variablesOfInterest, evidence);
        }
        else {
            return null;
        }
    }


    @Override
    public void setPostResolutionEvidence (EvidenceCase postResolutionEvidence)
    {
        super.setPostResolutionEvidence (postResolutionEvidence);
        try
        {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e)
        {
            e.printStackTrace();
        }

    }

    @Override
    public void setPreResolutionEvidence (EvidenceCase preResolutionEvidence)
    {
        super.setPreResolutionEvidence (preResolutionEvidence);
        try {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e) {
            e.printStackTrace();
        }
    }

    /**
     /**
     * Creates the <code>clusterForest</code>, introduces evidence and calls
     * <code>collectEvidence</code> in all the root clusters
     * @param variables <code>ArrayList</code> of <code>Variable</code>
     * @return One marginalized potential with the
     *         <code>variablesOfInterest</code> join probability table.
     *         <code>Potential</code>
     */
    //  * @param evidenceCase <code>EvidenceCase</code>
    @Override
    public TablePotential getJointProbability (List<Variable> variables)
    {
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        if(!isEvidencePropagated)
        {
            propagateProbabilities ();
        }
        ClusterOfVariables queryCluster = getQueryCluster (clusterForest, variables);

        TablePotential jointProbability = null;
        /*
        ESTA MAL!!!
        TablePotential jointProbability = (TablePotential)DiscretePotentialOperations.marginalize (queryCluster.getPosteriorPotential (storageLevel), variables);
         */

        // TODO Investigate why at this point the potential's role is CONDITIONAL PROBABILITY
        jointProbability.setPotentialRole (PotentialRole.JOINT_PROBABILITY);
        try
        {
            jointProbability = DiscretePotentialOperations.normalize (jointProbability);
        }
        catch (NormalizeNullVectorException e)
        {
            e.printStackTrace();
        }
        return jointProbability;
    }

    /** Looks for the cluster that contains all the <code>queryVariables</code>
     * @param clusterForest <code>ClusterForest</code>
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @return A <code>ClusterOfVariables</code> */
    protected ClusterOfVariables getQueryCluster (ClusterForest clusterForest,
                                                  List<Variable> queryVariables)
    {
        // Brute force algorithm
        int numQueryVariables = queryVariables.size ();
        for (ClusterOfVariables cluster : clusterForest.getNodes ())
        {
            List<Variable> clusterVariables = cluster.getVariables ();
            if ((clusterVariables.size () >= numQueryVariables)
                    && (clusterVariables.containsAll (queryVariables)))
            {
                return cluster;
            }
        }
        return null;
    }

    private void updateEvidence() throws IncompatibleEvidenceException
    {
        evidence = joinPreAndPostResolutionEvidence ();

        if (!netCompiled) {
            compilePriorPotentials ();
        }
        introduceEvidence (evidence);
        isEvidencePropagated = false;
    }

    private void propagateProbabilities ()
    {
        // Profiling
        clusterForest.initializeMaxProbNetSizeCPT();
        clusterForest.initializeMaxProbNetSizeVar();
        switch (networkType) {
            // propagates evidence, according to the type of network in use
            case "BayesianNetwork":
            case "InfluenceDiagram":
                // collects the evidence and assigns the resulting potential
                // as the posterior potential of this root cluster
                // am TablePotential collectedEvidence = cluster.collectEvidence (storageLevel);
                for (ClusterOfVariables cluster : clusterForest.getRootClusters ()) {
                    List<TablePotential> collectedEvidence = cluster.collectEvidence (storageLevel,networkType,null);
                    cluster.setPosteriorPotential (collectedEvidence);
                    cluster.distributeEvidence (storageLevel,networkType);
                }
                break;
            case "LIMID":
                // We retrieve all the decision variables in topological order, as we will iterate over them
                List<Variable> decisionOrderReversed = probNetDecisionsOrdered;
                List<Variable> decisionFamily;
                // of which the order has to be flipped over, as they need to be went over in reverse order
                Collections.reverse(decisionOrderReversed);
                // Now, the decisions are iterated. Each one of the will be a "root" of the junction tree in
                // the recollection of evidence. So, in each iteration we hace to direct
                // all the nodes to the "root" node
                ClusterOfVariables decisionCluster;
                // We will iterate again over the tree, so certain variables have to be set up
                clusterForest.emptyDecisionRootTreated();
                clusterForest.setIsFirstDecision(true);
                clusterForest.setPreviousRoot(null);
                clusterForest.setAlgorithmRefinementLIMD(this.algorithmRefinementLIMID);
                // Every decision is iterated in reverse temporal ordering
                for (Variable decision : decisionOrderReversed) {
                    // We get the clique that has the fa(decision), that will be the new "root", and for that
                    // the list is initialized
                    decisionFamily = new ArrayList<>();
                    // Then decision is added
                    decisionFamily.add(decision);
                    // along with all its parents variables
                    for (Node decisionParentNode : probNet.getNode(decision).getParents()) {
                        decisionFamily.add(decisionParentNode.getVariable());
                    }
                    // And an appropriated cluster is looked for
                    decisionCluster = clusterForest.getClusterContainsFamily(decisionFamily);
                    // And we let the cluster forest know which decision variable of the SPU iteration is being treated
                    clusterForest.setDecisionRootBeingTreatedVariable(decision);
                    // If the same "root" was already considered a root, it is because it also
                    // hold the family of another decision, and therefore is not need of message passing
                    // We will iterate again over the tree, so certain variables have to be set up
                    clusterForest.emptyVisitedCliques();
                    // We let the cluster forest know which decision is being treated as root
                    clusterForest.setDecisionRootBeingTreated(decisionCluster);
                    // And which it neighbours are
                    clusterForest.addDecisionRootBeingTreatedNeighbours(decisionCluster.getParents());
                    clusterForest.addDecisionRootBeingTreatedNeighbours(decisionCluster.getChildren());
                    // And the information of its family
                    clusterForest.setDecisionRootBeingTreatedFamily(decisionFamily);
                    // As well as the information of whether it is the last decision or not
                    clusterForest.setIsLastDecision(decisionOrderReversed.
                            get(decisionOrderReversed.size()-1).getName().
                            compareTo(decision.getName()) == 0);
                    // The evidence will be collected
                    List<TablePotential> collectedEvidence = decisionCluster.
                            collectEvidence(storageLevel,networkType,null);
                    decisionCluster.setPosteriorPotential(collectedEvidence);
                    // TODO: check if LIMIDs need to distribute the evidence
                        /* decisionCluster.distributeEvidence(storageLevel, networkType); */
                    // We need to empty the upgoing messages (mailboxes in nilsson2000) for the next iteration
                    for (ClusterOfVariables cliqueVisited : clusterForest.getVisitedCliques()) {
                        cliqueVisited.upgoingMessage = null;
                    }
                    // A new decision has been treated as root, and it is necessary to know this later
                    clusterForest.addDecisionRootTreated(decisionCluster);
                    // and to restore some values of different variables
                    clusterForest.setIsFirstDecision(false);
                    clusterForest.setPathCalculated(false);
                    clusterForest.emptyPreviousMessageToBeDeleted();
                    clusterForest.setPreviousRoot(decisionCluster);
                }
                break;
        }
/*        // After the process, the profiling must be updated
        acProfiling.updateJunctionTreeMaxSize(clusterForest.getMaxProbNetSizeCPT(),
                clusterForest.getMaxProbNetSizeVar());*/
        isEvidencePropagated = true;
    }

    private EvidenceCase joinPreAndPostResolutionEvidence ()
            throws IncompatibleEvidenceException
    {
        EvidenceCase evidence = new EvidenceCase (getPreResolutionEvidence ());
        try
        {
            evidence.addFindings (getPostResolutionEvidence ().getFindings ());
        }
        catch (InvalidStateException e)
        {
            e.printStackTrace ();
        }
        return evidence;
    }

    /**
     * For each <code>Finding</code> in the <code>EvidenceCase</code> gets the
     * <code>Potential</code> associated to the probability and insert this in
     * the <code>ClusterOfVariables</code> associated to the finding variable
     * @param evidenceCase <code>EvidenceCase</code>.
     */
    private void introduceEvidence (EvidenceCase evidenceCase)
    {
        // gets the evidence in an ArrayList<Potential>
        List<Finding> findings = null;
        if (evidenceCase != null) {
            findings = evidenceCase.getFindings ();
        }
        if ((findings != null) && (findings.size () > 0)) {
            ArrayList<TablePotential> evidencePotentials = new ArrayList<> ();
            for (Finding finding : findings)
            {
                // Role = JOIN_PROBABILITY only for Bayesian Networks
                try
                {
                    evidencePotentials.add (finding.getVariable ().deltaTablePotential (finding.getState ()));
                }
                catch (InvalidStateException e)
                {
                    // Can not happen
                }
            }
            // inserts the evidence
            for (TablePotential potential : evidencePotentials)
            {
                // each potential has only one variable in the 0 position
                Variable variable = potential.getVariables ().get (0);
                // selects a cluster containing the variable
                ClusterOfVariables cluster = clusterForest.getCluster (variable);
                cluster.addEvidencePotential (potential);
            }
        }
    }

    /** @return storageLevel <code>StorageLevel</code>. */
    public StorageLevel getStorageLevel ()
    {
        return storageLevel;
    }

    /** @param storageLevel <code>StorageLevel</code>. */
    public void setStorageLevel (StorageLevel storageLevel)
    {
        this.storageLevel = storageLevel;
    }

    /**
     * Creates a <code>ClusterForest</code> given the potentials stored in the
     * <code>probNet</code>
     */
    public void compilePriorPotentials ()
    {
        try
        {
            // If there are decisions, and we are not dealing with the LIMID version of an ID,
            // the informational links must be drawn
            if (probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ()) &&
                    networkType.compareTo("InfluenceDiagram") == 0) {
                drawInformationalLinks(probNet);
            }

            ProbNet markovNet = UtilMarkovNet.buildMarkovNet (probNet.getPotentials ());

            if (probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ())) {
                // Build list of variables to eliminate
                List<Variable> variablesToEliminate = probNet.getChanceAndDecisionVariables();
                // Evidence variables are removed from the list
                variablesToEliminate.removeAll(evidence.getVariables());
                // And also conditioning variables are removed
                variablesToEliminate.removeAll(getConditioningVariables());
                // The heuristic will be chosen depending on which type of network we are dealing with
                switch (networkType) {
                    case "InfluenceDiagram":
                        PartialOrder partialOrder = new PartialOrder(probNet);
                        // An heuristic is obtained taking in count different variables
                        heuristic = influenceDiagramHeuristic(markovNet, new ArrayList<Variable>(), new ArrayList<Variable>(), new ArrayList<Variable>(), variablesToEliminate, partialOrder);
                        break;
                    case "LIMID":
                        // The markov network losses some informational links,
                        // and in the event of facing a LIMID version of an ID,
                        // these are added to the markovNet
                        markovNet = getMoralProbNet(probNet,markovNet);
                        markovNet.setName(probNet.getName());
                        heuristic = LIMIDHeuristic(markovNet,variablesToEliminate);
                        break;
                }
            }
            else {
                heuristic = bayesianNetworkHeuristic(markovNet);
            }
            // With both the markov network and the heuristic, a cluster forest is created
            clusterForest = createForest (markovNet, heuristic, (ArrayList<Variable>) probNet.getVariables(NodeType.DECISION),networkType);

/*            clusterForest.setMeasureSize(acProfiling.getMeasureSize());
            clusterForest.setMeasureTime(acProfiling.getMeasureTime());*/

            // Multiply prior potentials in each clique to form one prior potential
            for (ClusterOfVariables rootCluster : clusterForest.getRootClusters ()) {
                rootCluster.compilePriorPotentials ();
            }
            netCompiled = true;
        }
        catch (DoEditException | NonProjectablePotentialException | WrongCriterionException |
                WrongGraphStructureException e)
        {
            e.printStackTrace ();
        }
    }


    /**
     * Creates an heuristic associated to <code>network</code>
     * @param markovNetwork <code>MarkovDecisionNetwork</code>
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic bayesianNetworkHeuristic (ProbNet markovNetwork) {
        return heuristicFactory.getHeuristic(markovNetwork, Arrays.asList(markovNetwork.getChanceAndDecisionVariables()));
    }

    /**
     * Creates an heuristic associated to <code>network</code>
     * @param markovNetwork <code>MarkovDecisionNetwork</code>
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic LIMIDHeuristic (ProbNet markovNetwork, List<Variable> variablesToEliminate) {
        return heuristicFactory.getHeuristic(markovNetwork, Arrays.asList(variablesToEliminate));
    }

    /**
     * Creates an heuristic associated to <code>network</code>
     *
     * @param markovNetworkInference
     *            <code>MarkovDecisionNetwork</code>
     * @param queryVariables Queried variables
     * @param conditioningVariables Conditioning variables
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic influenceDiagramHeuristic(ProbNet markovNetworkInference,
                                                           List<Variable> queryVariables, List<Variable> evidenceVariables,
                                                           List<Variable> conditioningVariables,  List<Variable> variablesToEliminate, PartialOrder partialOrder) {

        //Maybe this step is not necessary, because "pre & post" or "only post"?
        List<List<Variable>> projectedOrderVariables;

        projectedOrderVariables = partialOrder.projectPartialOrder(queryVariables, evidenceVariables, conditioningVariables, variablesToEliminate);

        return heuristicFactory.getHeuristic(markovNetworkInference, projectedOrderVariables);
    }


    @Override
    public Potential getOptimizedPolicy(Variable decisionVariable)
            throws IncompatibleEvidenceException, UnexpectedInferenceException {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public Potential getExpectedUtilities(Variable decisionVariable)
            throws IncompatibleEvidenceException, UnexpectedInferenceException {
        // TODO Auto-generated method stub
        return null;
    }

    // To use when decisions appear in the network
    private void drawInformationalLinks(ProbNet probNet) {
        // First, we retrieve the decision variables from the network
        List<Variable> decisionVariables = probNet.getVariables(NodeType.DECISION);
        // We need some auxiliary variables
        List<Variable> orderedDecisionVariables;
        Variable upperDecisionVariable;
        Node upperDecisionNode;
        Variable lowerDecisionVariable;
        Node lowerDecisionNode;

        // It's only necessary to add "no forgetting arcs" when there is more than one decision node
        if (decisionVariables.size() > 1) {
            // If so, we order the decision variables
            orderedDecisionVariables = ProbNetOperations.sortTopologically(probNet, decisionVariables);
            // There is no need to treat the last decision, as it does not have decisions after it
            for (int i = 0; i < orderedDecisionVariables.size() - 1; i++) {
                // The "upper" variable is the one that is before in the order
                upperDecisionVariable = orderedDecisionVariables.get(i);
                // We retrieve also its node
                upperDecisionNode = probNet.getNode(upperDecisionVariable);
                // And then, the "lower" decision, that comes after the "upperNode"
                lowerDecisionVariable = orderedDecisionVariables.get(i + 1);
                // We retrieve also its node
                lowerDecisionNode = probNet.getNode(lowerDecisionVariable);
                // Should the upper decision not be a father of the lower decision.
                if (!lowerDecisionNode.isParent(upperDecisionNode)) {
                    // a new link is created for the former has to be a father of the latter
                    probNet.addLink(upperDecisionNode, lowerDecisionNode,true);
                }
            }
        }
    }

    public static ProbNet getMoralProbNetWithNoPotentials(ProbNet probNet) {

        ProbNet moralProbNet = new ProbNet(MarkovNetworkType.getUniqueInstance());
        ProbNet probNetCopy = probNet.copy();

        if (probNetCopy.hasConstraint(OnlyDirectedLinks.class)) {
            // The new moral network is created
            try {
                moralProbNet.addConstraint(new OnlyUndirectedLinks(), true);
            } catch (ConstraintViolationException e) {
                e.printStackTrace();
            }
            // Auxiliary variables
            int j, k;
            List<Node> nodeParents;
            Node firstParent, otherParent;
            Node node1;
            Node node2;
            Node newNode1;
            Node newNode2;
            // Marry parents, if they were not married
            for (Node node : probNetCopy.getNodes()) {
                nodeParents = node.getParents();
                for (j = 0; j < nodeParents.size() - 1; j++) {
                    firstParent = nodeParents.get(j);
                    for (k = j + 1; k < nodeParents.size(); k++) {
                        otherParent = nodeParents.get(k);
                        if ((probNetCopy.getLink(firstParent, otherParent, true) == null) &&
                                probNetCopy.getLink(otherParent, firstParent, true) == null) {
                            probNetCopy.marry(Arrays.asList(firstParent, otherParent));
                        }
                    }
                }
            }
            // The ID is moralized, know it has to lose the direction of the links and the utility nodes
            for (Link link : probNetCopy.getLinks()) {
                node1 = (Node)link.getNode1();
                node2 = (Node)link.getNode2();
                if (node1.getNodeType() != NodeType.UTILITY && node2.getNodeType() != NodeType.UTILITY) {
                    // First node in the link
                    newNode1 = new Node(moralProbNet,node1.getVariable(),node1.getNodeType());
                    if (!moralProbNet.containsVariable(newNode1.getVariable().getName())) {
                        moralProbNet.addNode(newNode1);
                    }
                    // Second node of the link
                    newNode2 = new Node(moralProbNet,node2.getVariable(),node2.getNodeType());
                    if (!moralProbNet.containsVariable(newNode2.getVariable().getName())) {
                        moralProbNet.addNode(newNode2);
                    }
                    // The sibling relationship is created
                    if (moralProbNet.getLink(newNode1, newNode2, false) == null) {
                        moralProbNet.addLink(newNode1, newNode2, false);
                    }

                }
            }
        }
        // If it was already an undirected network, the received network is returned
        else {
            moralProbNet = probNet.copy();
        }
        // The calculated moralized network is returned
        return moralProbNet;
    }

    /**
     * Calculates the moral network using the original network
     * plus the markov net calculated by OpenMarkov.
     *
     * The latter has all the potentials while the former will be used to add all the links needed.
     *
     * @param probNet The original network
     * @param markovNet The markov net of the original network
     * @return the moral graph without potentials at all
     */
    public static ProbNet getMoralProbNet(ProbNet probNet, ProbNet markovNet) {

        ProbNet moralProbNet = markovNet.copy(); //new ProbNet(MarkovNetworkType.getUniqueInstance());
        ProbNet probNetCopy = probNet.copy();

        if (probNetCopy.hasConstraint(OnlyDirectedLinks.class)) {

            // Auxiliary variables
            int j, k;
            List<Node> nodeParents;
            Node firstParent, otherParent;
            Node node1;
            Node node2;
            Node newNode1 = null;
            Node newNode2 = null;
            // Marry parents, if they were not married
            for (Node node : probNetCopy.getNodes()) {
                nodeParents = node.getParents();
                for (j = 0; j < nodeParents.size() - 1; j++) {
                    firstParent = nodeParents.get(j);
                    for (k = j + 1; k < nodeParents.size(); k++) {
                        otherParent = nodeParents.get(k);
                        if ((probNetCopy.getLink(firstParent, otherParent, true) == null) &&
                                probNetCopy.getLink(otherParent, firstParent, true) == null) {
                            probNetCopy.marry(Arrays.asList(firstParent, otherParent));
                        }
                    }
                }
            }

            // The ID is moralized, know it has to lose the direction of the links and the utility nodes
            for (Link link : probNetCopy.getLinks()) {
                node1 = (Node)link.getNode1();
                node2 = (Node)link.getNode2();
                if (node1.getNodeType() != NodeType.UTILITY && node2.getNodeType() != NodeType.UTILITY) {
                    try {
                        // First node in the link
                        //newNode1 = new Node(moralProbNet,node1.getVariable(),node1.getNodeType());
                        newNode1 = moralProbNet.getNode(node1.getVariable().getName());
                        // Second node of the link
                        //newNode2 = new Node(moralProbNet,node2.getVariable(),node2.getNodeType());
                        newNode2 = moralProbNet.getNode(node2.getVariable().getName());
                    } catch (NodeNotFoundException e) {
                        e.printStackTrace();
                    }

                    // The nodes will already belong to the link, so only the new sibling link between the nodes
                    // will be added to the network, if it was not already present
                    if (moralProbNet.getLink(newNode1, newNode2, false) == null) {
                        moralProbNet.addLink(newNode1, newNode2, false);
                    }
                }
            }
        }
        // If it was already an undirected network, the received network is returned
        else {
            moralProbNet = probNet.copy();
        }
        // The calculated moralized network is returned
        return moralProbNet;
    }

    // TODO: to put this in the core
    /**
     * [nilsson2000, page 439]
     * @param probNet a soluble LIMID
     * @return A minimal version of the soluble LIMID where all the nodes that are non requisites
     * have been removed
     */
    public static ProbNet reduceSolubleLIMID(ProbNet probNet) {
        ProbNet reducedLIMID = probNet.copy();

        boolean nonRequisite;

        List<Variable> decisionVariables = reducedLIMID.getVariables(NodeType.DECISION);
        List<Variable> orderedDecisionVariables;
        Node orderedDecisionNode;

        List<Node> decisionParents;
        List<Node> familyDecisionNode;
        List<Node> descendantUtilityNodes;
        Iterator descendantUtilityNodesIterator;

        List<Node> aSet;
        List<Node> bSet;
        List<Node> cSet;

        if (decisionVariables.size() > 1) {
            orderedDecisionVariables = ProbNetOperations.sortTopologically(reducedLIMID, decisionVariables);
        }
        else {
            orderedDecisionVariables = decisionVariables;
        }


        // For every decision node i, moving from decision node k to 1, meaning in reverse order,
        // there must be removed the arcs from non-requisite parents of decision node i.
        for (int i = orderedDecisionVariables.size() - 1 ; i >= 0 ; i--) {

            orderedDecisionNode = reducedLIMID.getNode(orderedDecisionVariables.get(i));

            // The non-requisite parents are those that do satisfy the following condition:
            // A node n that belong to the group pa(d)
            // u ⊥ n | (fa(d) \ {n})
            // for every utility node that u that belong to the group de(d)

            // In other words, a node n that is a parent of a decision node d that is d-separated
            // of every utility node that is a descendant of that decision node d given the family of d without the
            // node n, is said to be a non-requisite


            decisionParents = reducedLIMID.getParents(orderedDecisionNode);
            familyDecisionNode = new ArrayList<>(decisionParents);
            familyDecisionNode.add(orderedDecisionNode);

            descendantUtilityNodes = getUtilityNodesDescendant(reducedLIMID,orderedDecisionNode);

            // We iterate over the parents of the decision node
            for (Node decisionParent : decisionParents) {
                nonRequisite = true;
                descendantUtilityNodesIterator = descendantUtilityNodes.iterator();
                // The parent has to be d-separated from every utility descendant of the
                // decision to be a non-requisite
                while (descendantUtilityNodesIterator.hasNext() && nonRequisite) {
                    // aSet: u
                    aSet = Arrays.asList((Node)descendantUtilityNodesIterator.next());
                    // bSet: n
                    bSet = Arrays.asList(decisionParent);
                    // cSet: (fa(d) \ {n})
                    cSet = new ArrayList<>(familyDecisionNode);
                    cSet.remove(decisionParent);
                    // The node will be a non-requisite if is d-separated from the utility, given the cSet
                    nonRequisite = dSeparared(aSet,bSet,cSet);
                }
                // If the parent is a non-requisite, its link to the decision can be removed
                if (nonRequisite) {
                    reducedLIMID.removeLink(decisionParent,orderedDecisionNode,true);
                }
            }
        }

        return reducedLIMID;
    }

    // TODO: to put this in the core
    private static List<Node> getUtilityNodesDescendant(ProbNet probNet, Node node) {

        Stack<Node> descendantNodes = new Stack<> ();
        List<Node> descendantUtilityNodes = new ArrayList<>();

        descendantNodes.push (node);
        while(!descendantNodes.isEmpty ()) {
            Node descendantNode = descendantNodes.pop();
            // Should the descendant be an utility node, it is added to the list
            if(descendantNode.getNodeType() == NodeType.UTILITY) {
                descendantUtilityNodes.add(descendantNode);
            }
            // The children of the descendant are added to the stack
            for(Node descendant : probNet.getChildren (descendantNode)) {
                descendantNodes.push(descendant);
            }
        }
        return descendantUtilityNodes;
    }

    // TODO: to put this in the core

    /**
     *
     * Adapted from [koller2009, algorithm 3.1]
     *
     * A trail (t) (a sequence of nodes that are connected
     * by arcs, not necessarily following the directions) from
     * node (a) to node (b) in a DAG (D) is said to be blocked
     * by S if it contains a node (n) ∈ (t) such that either n ∈ S
     * and arcs of (t) do not meet head-to-head at n, or n and
     * all its descendants are not in S, and arcs of (t) meet
     * head-to-head at n. A trail that is not blocked by S is
     * said to be active. Two subsets A and B of nodes are
     * d-separated by S if all trails from A to B are blocked
     * by S.
     *
     * A path between two nodes is always active
     *
     * There are four kinds of paths when three nodes are involved.
     *
     * Three of them are:
     *
     * A -> N -> C
     * A <- N <- C
     * A <- N -> C
     *
     * In this kind of paths, if N belongs to S, the path is
     * blocked by S. Or,in other words, the path is active iif N is not active
     *
     * The last option is:
     *
     * A -> N <- C
     *
     * In this case, if N and its descendants are not in S, the
     * path is blocked by S.
     *
     * @param aSet One of the vertex of the path
     * @param bSet The other vertex of the path
     * @param cSet The set of observed variables
     *
     */

    // Básicamente, en los tres primeros casos,
    // Si en el camino que pasa por X los enlaces no se encuentran
    // cabeza con cabeza y X no pertenece a C, el camino está activo

    // Si en el camino que pasa por X los enlaces se encuentran
    // cabeza con cabeza y si X o alguno de sus descendientes
    // pertenece a C, el camino está activo.

    // Pag. 74 Koller, algoritmo.

    // Es más fácil si se entiende a C como las vbles observadas...

    public static boolean dSeparared(List<Node> aSet, List<Node> bSet, List<Node> cSet) {

        boolean dSeparated = true;

        Iterator<Node> aIterator = aSet.iterator();

        while (dSeparated && aIterator.hasNext()) {
            Iterator<Node> bIterator = bSet.iterator();

            // Base case, if A and B are directly connected, the path is open and they are not d-separated
            Iterator<Node> rIterator = reachableNodes(aIterator.next(),cSet).iterator();
            while (dSeparated && bIterator.hasNext()) {
                Node b = bIterator.next();
                while (dSeparated && rIterator.hasNext()) {
                    if (b.equals(rIterator.next())) {
                        dSeparated = false;
                    }
                }
            }
        }

        return dSeparated;

    }

    // TODO: to put this in the core
    private enum Direction {
        UP, DOWN
    }

    // TODO: to put this in the core
    private static class NodeDirection {
        private Node node;
        private Direction direction;

        public NodeDirection (Node node, Direction direction) {
            this.node = node;
            this.direction = direction;
        }

        protected Node getNode() {
            return node;
        }

        protected Direction getDirection() {
            return direction;
        }

    }

    // TODO: to put this in the core
    /**
     * Adapted from [koller2009, algorithm 3.1]
     * @param a Source node
     * @param cSet Set of observations
     * @return A list of reachable variables
     */
    public static List<Node> reachableNodes(Node a, List<Node> cSet) {

        List<Node> reachableNodes = new ArrayList<>(); //List of reachable nodes
        Stack<Node> nodesToVisit = new Stack<>(); //List of nodes to be visited
        Node nodeToVisit;

        Stack<NodeDirection> nodesDirection = new Stack<>();

        List<NodeDirection> visitedNodesDirection = new ArrayList<>(); //List of visited nodes

        NodeDirection nodeDirection;

        List<Node> ancestorsC = new ArrayList<>(); //List of ancestors of the nodes of cSet

        nodesToVisit.addAll(cSet);

        // Phase I from [koller2009]: Insert all ancestors of Z into V
        while(!nodesToVisit.isEmpty()) {
            // Select some node from the list
            nodeToVisit = nodesToVisit.pop();
            if (!ancestorsC.contains(nodeToVisit)) {
                // The node's parents need to be visited
                for (Node nodeToVisitParent : nodeToVisit.getParents()) {
                    if (!nodesToVisit.contains(nodeToVisitParent)) {
                        nodesToVisit.add(nodeToVisitParent);
                    }
                }
            }
            // The node is ancestor of evidence
            if (!ancestorsC.contains(nodeToVisit)) {
                ancestorsC.add(nodeToVisit);
            }
        }

        //Phase II from [koller2009]: traverse active trails starting from X
        nodesDirection.clear();
        // The pair (Node,direction) to be visited
        nodesDirection.push(new NodeDirection(a, Direction.UP));
        // The list for pairs (Node,direction) visited
        visitedNodesDirection.clear();
        // List for the nodes reachable via active trail
        reachableNodes.clear();

        while (!nodesDirection.isEmpty()) {
            // A pair (Node,direction) is selected from the list
            nodeDirection = nodesDirection.pop();
            if (!visitedNodesDirectionContainsNode(visitedNodesDirection,nodeDirection)) { //!visitedNodesDirection.contains(nodeDirection)
                if (!cSet.contains(nodeDirection.getNode())) {
                    if (!reachableNodes.contains(nodeDirection.getNode())) {
                        reachableNodes.add(nodeDirection.getNode()); // The node is reachable
                    }
                }
                visitedNodesDirection.add(nodeDirection); //Mark the pair (Node,direction) as visited
                if (nodeDirection.getDirection().equals(Direction.UP) &&
                        !cSet.contains(nodeDirection.getNode())) { // Trail up through Node active if Node not in cSet (observations)
                    // for each node that belongs to the pair's node fathers
                    for (Node nodeDirectionParent : nodeDirection.getNode().getParents()) {
                        // Pair node's parents to be visited form bottom
                        nodesDirection.add(new NodeDirection(nodeDirectionParent, Direction.UP));
                    }
                    // for each node that belongs to pair's node children
                    for (Node nodeDirectionChild : nodeDirection.getNode().getChildren()) {
                        // Pair's node children to be visited from top
                        nodesDirection.add(new NodeDirection(nodeDirectionChild, Direction.DOWN));
                    }
                } else if (nodeDirection.getDirection().equals(Direction.DOWN)) { //Trails down through pair's node
                    if (!cSet.contains(nodeDirection.getNode())) {
                        // Downward trails to pair's node children are active
                        // for each node that belongs to pair's node children
                        for (Node nodeDirectionChild : nodeDirection.getNode().getChildren()) {
                            // pair's node children to be visited form top
                            nodesDirection.add(new NodeDirection(nodeDirectionChild, Direction.DOWN));
                        }
                    }
                    if (ancestorsC.contains(nodeDirection.getNode())) { // v-structure trails are active
                        // pair's node parents to be visited form bottom
                        // for each node that belongs to pair's node fathers
                        for (Node nodeDirectionParent : nodeDirection.getNode().getParents()) {
                            // pair's node parents to be visited form bottom
                            nodesDirection.add(new NodeDirection(nodeDirectionParent, Direction.UP));
                        }
                    }
                }
            }
        }
        // Reachable nodes are returned
        return reachableNodes;
    }

    private static boolean visitedNodesDirectionContainsNode(List<NodeDirection> visitedNodesDirection, NodeDirection nodeDirection) {
        boolean alreadyVisited = false;
        NodeDirection visitedNodeDirection;
        String nodeDirectionName = nodeDirection.getNode().getName();
        Direction nodeDirectionDirection = nodeDirection.getDirection();
        for (int i = 0 ; i < visitedNodesDirection.size() && !alreadyVisited ; i++) {
            visitedNodeDirection = visitedNodesDirection.get(i);
            if (visitedNodeDirection.getNode().getName().compareTo(nodeDirectionName) == 0 &&
                    visitedNodeDirection.getDirection().equals(nodeDirectionDirection)) {
                alreadyVisited = true;
            }
        }
        return alreadyVisited;
    }

    public String toString ()
    {
        StringBuilder buffer = new StringBuilder(this.getClass ().getSimpleName () + "\n");
        buffer.append("Storage level: ").append(storageLevel).append("\n");
        /*
         * if (heuristic != null) { buffer.append("Elimination heuristic: " +
         * heuristic.getClass().getSimpleName() + ". "); } else {
         * buffer.append("No elimination heuristic. "); }
         */
        if (netCompiled)
        {
            buffer.append ("Net compiled.");
        }
        else
        {
            buffer.append ("Net not compiled.");
        }
        return buffer.toString ();
    }

}
